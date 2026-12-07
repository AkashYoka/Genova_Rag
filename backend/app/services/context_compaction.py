"""Token-budget conversation context compaction.

When prompt history approaches CONTEXT_COMPACTION_THRESHOLD of the usable
input budget, older turns are summarized into ``ChatSession.context_summary``
and recent messages are kept verbatim. Original ``chat_messages`` rows are
never deleted.

Memory is stored as structured JSON under ``[Conversation memory]`` so
incremental cycles merge document-scoped facts instead of rewriting free prose.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from app.config import get_settings

logger = logging.getLogger(__name__)

# Per-session lock to avoid concurrent compactors overwriting each other.
_SESSION_LOCKS: Dict[str, threading.Lock] = {}
_SESSION_LOCKS_GUARD = threading.Lock()

_LAST_COMPACTION_STATS: Dict[str, Any] = {}

_COMPACT_MARKER = "[Conversation memory]"

_MEMORY_SCHEMA_KEYS = (
    "objective",
    "documents",
    "findings_by_document",
    "numerical_values",
    "exceptions_conditions",
    "comparisons",
    "conclusions",
    "unresolved",
    "source_refs",
    "legacy_prose",
)


def get_last_compaction_stats() -> Dict[str, Any]:
    """Telemetry from the most recent compaction attempt in this process."""
    return dict(_LAST_COMPACTION_STATS)


def _session_lock(session_id: str) -> threading.Lock:
    with _SESSION_LOCKS_GUARD:
        lock = _SESSION_LOCKS.get(session_id)
        if lock is None:
            lock = threading.Lock()
            _SESSION_LOCKS[session_id] = lock
        return lock


def count_tokens(text: str) -> int:
    """Count tokens for budget checks.

    Prefers ``tiktoken`` (cl100k_base) when installed. Falls back to a
    whitespace/punctuation segment counter — not raw character length.
    """
    raw = text or ""
    if not raw:
        return 0
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(raw))
    except Exception:
        pass
    parts = re.findall(r"\w+|[^\w\s]", raw, flags=re.UNICODE)
    return max(1, len(parts))


def count_messages_tokens(messages: Sequence[Dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "")
        # Role label + content; small constant for turn separators.
        total += count_tokens(f"{role}: {content}") + 4
    return total


def context_window_tokens(*, llm_provider: Optional[str] = None) -> int:
    """Resolve model context window from settings (not a single hardcoded size)."""
    settings = get_settings()
    provider = (llm_provider or getattr(settings, "default_llm_provider", None) or "bedrock")
    provider = str(provider).strip().lower()
    if provider == "ollama":
        return max(
            1024,
            int(getattr(settings, "OLLAMA_CONTEXT_WINDOW_TOKENS", 8192) or 8192),
        )
    return max(
        1024,
        int(getattr(settings, "BEDROCK_CONTEXT_WINDOW_TOKENS", 128000) or 128000),
    )


def usable_input_budget_tokens(*, llm_provider: Optional[str] = None) -> int:
    """Tokens available for conversation history after system/RAG/output reserves."""
    settings = get_settings()
    window = context_window_tokens(llm_provider=llm_provider)
    reserved = (
        int(getattr(settings, "CONTEXT_RESERVED_OUTPUT_TOKENS", 1024) or 1024)
        + int(getattr(settings, "CONTEXT_SYSTEM_PROMPT_RESERVE_TOKENS", 2000) or 2000)
        + int(getattr(settings, "CONTEXT_RAG_RESERVE_TOKENS", 8000) or 8000)
    )
    return max(512, window - reserved)


def utilization_ratio(
    history_tokens: int,
    *,
    llm_provider: Optional[str] = None,
) -> float:
    budget = usable_input_budget_tokens(llm_provider=llm_provider)
    if budget <= 0:
        return 1.0
    return float(history_tokens) / float(budget)


def empty_structured_memory() -> Dict[str, Any]:
    """Canonical empty structured conversation memory."""
    return {
        "objective": "",
        "documents": [],
        "findings_by_document": [],
        "numerical_values": [],
        "exceptions_conditions": [],
        "comparisons": [],
        "conclusions": [],
        "unresolved": [],
        "source_refs": [],
        "legacy_prose": "",
    }


def _strip_marker(text: str) -> str:
    raw = (text or "").strip()
    if raw.startswith(_COMPACT_MARKER):
        raw = raw[len(_COMPACT_MARKER) :].lstrip("\n").strip()
    return raw


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from model output (raw or fenced)."""
    raw = _strip_marker(text)
    if not raw:
        return None
    candidates = [raw]
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, flags=re.I)
    if fence:
        candidates.insert(0, fence.group(1).strip())
    # First object braces if prose wraps JSON.
    brace = re.search(r"\{[\s\S]*\}", raw)
    if brace:
        candidates.append(brace.group(0))
    for cand in candidates:
        try:
            data = json.loads(cand)
        except Exception:
            continue
        if isinstance(data, dict):
            return data
    return None


def parse_structured_memory(text: Optional[str]) -> Dict[str, Any]:
    """Parse stored summary into structured memory (legacy prose → legacy_prose)."""
    mem = empty_structured_memory()
    raw = (text or "").strip()
    if not raw:
        return mem
    parsed = _extract_json_object(raw)
    if not parsed:
        mem["legacy_prose"] = _strip_marker(raw)
        return mem
    for key in _MEMORY_SCHEMA_KEYS:
        if key not in parsed:
            continue
        val = parsed.get(key)
        if key == "objective" or key == "legacy_prose":
            mem[key] = str(val or "").strip()
        elif isinstance(val, list):
            mem[key] = [x for x in val if x is not None]
    return mem


def serialize_structured_memory(memory: Dict[str, Any]) -> str:
    """Persist structured memory with the compact marker prefix."""
    payload = empty_structured_memory()
    for key in _MEMORY_SCHEMA_KEYS:
        if key in memory:
            payload[key] = memory[key]
    body = json.dumps(payload, ensure_ascii=False, indent=2)
    return f"{_COMPACT_MARKER}\n{body}"


def _norm_key(*parts: Any) -> str:
    bits = []
    for p in parts:
        s = str(p or "").strip().lower()
        if s:
            bits.append(s)
    return "|".join(bits)


def _dedupe_append(
    items: List[Any],
    new_item: Any,
    *,
    key_fn,
) -> None:
    if new_item is None:
        return
    key = key_fn(new_item)
    if not key:
        return
    existing = {key_fn(x) for x in items}
    if key in existing:
        return
    items.append(new_item)


def _doc_entry_key(item: Any) -> str:
    if not isinstance(item, dict):
        return _norm_key(item)
    return _norm_key(item.get("document_id"), item.get("filename"))


def _finding_bucket_key(item: Any) -> str:
    if not isinstance(item, dict):
        return _norm_key(item)
    return _norm_key(item.get("document_id"), item.get("filename"))


def _finding_text_key(item: Any) -> str:
    if not isinstance(item, dict):
        return _norm_key(item)
    return _norm_key(item.get("text"), item.get("page"))


def _number_key(item: Any) -> str:
    if not isinstance(item, dict):
        return _norm_key(item)
    return _norm_key(
        item.get("value"),
        item.get("unit"),
        item.get("meaning"),
        item.get("filename"),
        item.get("document_id"),
    )


def _exception_key(item: Any) -> str:
    if not isinstance(item, dict):
        return _norm_key(item)
    return _norm_key(
        item.get("text"),
        item.get("filename"),
        item.get("document_id"),
        item.get("page"),
    )


def _comparison_key(item: Any) -> str:
    if not isinstance(item, dict):
        return _norm_key(item)
    docs = item.get("documents") or []
    doc_bits = ",".join(sorted(str(d).strip().lower() for d in docs if d))
    return _norm_key(doc_bits, item.get("claim"), item.get("status"))


def _conclusion_key(item: Any) -> str:
    if not isinstance(item, dict):
        return _norm_key(item)
    return _norm_key(item.get("text"))


def _source_key(item: Any) -> str:
    if not isinstance(item, dict):
        return _norm_key(item)
    return _norm_key(item.get("document_id"), item.get("filename"), item.get("page"))


def _merge_findings_by_document(
    prior: List[Any],
    delta: List[Any],
) -> List[Dict[str, Any]]:
    buckets: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []

    def _ensure(entry: Dict[str, Any]) -> Dict[str, Any]:
        key = _finding_bucket_key(entry) or _norm_key(entry.get("filename") or "unknown")
        if key not in buckets:
            buckets[key] = {
                "filename": str(entry.get("filename") or "").strip(),
                "document_id": str(entry.get("document_id") or "").strip() or None,
                "findings": [],
            }
            order.append(key)
        else:
            if not buckets[key].get("filename") and entry.get("filename"):
                buckets[key]["filename"] = str(entry.get("filename")).strip()
            if not buckets[key].get("document_id") and entry.get("document_id"):
                buckets[key]["document_id"] = str(entry.get("document_id")).strip()
        return buckets[key]

    for src in (prior or []) + (delta or []):
        if not isinstance(src, dict):
            continue
        bucket = _ensure(src)
        for finding in src.get("findings") or []:
            if isinstance(finding, dict):
                _dedupe_append(bucket["findings"], finding, key_fn=_finding_text_key)
            elif isinstance(finding, str) and finding.strip():
                _dedupe_append(
                    bucket["findings"],
                    {"text": finding.strip()},
                    key_fn=_finding_text_key,
                )
        # Allow flat finding on the bucket itself.
        if src.get("text"):
            _dedupe_append(
                bucket["findings"],
                {
                    "text": str(src.get("text")).strip(),
                    "page": src.get("page"),
                    "related_question": src.get("related_question"),
                },
                key_fn=_finding_text_key,
            )
    return [buckets[k] for k in order if buckets[k].get("findings") or buckets[k].get("filename")]


def merge_structured_memory(
    prior: Optional[Dict[str, Any]],
    delta: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Deterministically merge a delta into prior structured memory.

    Historical document-scoped facts are preserved. Conflicts on the same
    number meaning are recorded in ``comparisons`` rather than overwritten.
    """
    base = parse_structured_memory(serialize_structured_memory(prior or {}))
    add = parse_structured_memory(serialize_structured_memory(delta or {}))

    if add.get("objective"):
        # Keep the earliest non-empty objective unless prior empty.
        if not base.get("objective"):
            base["objective"] = add["objective"]
        elif add["objective"] not in base["objective"]:
            # Append distinct objective notes rather than replace.
            base["objective"] = f"{base['objective']} | {add['objective']}"

    for doc in add.get("documents") or []:
        _dedupe_append(base["documents"], doc, key_fn=_doc_entry_key)

    base["findings_by_document"] = _merge_findings_by_document(
        base.get("findings_by_document") or [],
        add.get("findings_by_document") or [],
    )

    prior_numbers = list(base.get("numerical_values") or [])
    for num in add.get("numerical_values") or []:
        if not isinstance(num, dict):
            continue
        key = _number_key(num)
        clash = next(
            (
                p
                for p in prior_numbers
                if isinstance(p, dict)
                and _norm_key(p.get("meaning"), p.get("filename"), p.get("document_id"))
                == _norm_key(num.get("meaning"), num.get("filename"), num.get("document_id"))
                and _norm_key(p.get("value"), p.get("unit"))
                != _norm_key(num.get("value"), num.get("unit"))
            ),
            None,
        )
        if clash:
            _dedupe_append(
                base["comparisons"],
                {
                    "documents": list(
                        {
                            x
                            for x in [
                                clash.get("filename"),
                                num.get("filename"),
                            ]
                            if x
                        }
                    ),
                    "claim": (
                        f"Conflicting value for '{num.get('meaning')}': "
                        f"{clash.get('value')} {clash.get('unit') or ''} vs "
                        f"{num.get('value')} {num.get('unit') or ''}"
                    ).strip(),
                    "status": "conflict",
                },
                key_fn=_comparison_key,
            )
            # Keep both values; do not overwrite.
            _dedupe_append(base["numerical_values"], num, key_fn=_number_key)
            continue
        _dedupe_append(base["numerical_values"], num, key_fn=_number_key)

    for item in add.get("exceptions_conditions") or []:
        _dedupe_append(base["exceptions_conditions"], item, key_fn=_exception_key)
    for item in add.get("comparisons") or []:
        _dedupe_append(base["comparisons"], item, key_fn=_comparison_key)

    # Conclusions: keep prior unless delta marks supersedes=true with matching text key.
    prior_conclusions = list(base.get("conclusions") or [])
    for item in add.get("conclusions") or []:
        if not isinstance(item, dict):
            continue
        if item.get("supersedes"):
            # Drop conclusions that share based_on_documents overlap + similar meaning.
            target_docs = {
                str(d).strip().lower()
                for d in (item.get("based_on_documents") or [])
                if d
            }
            kept = []
            for old in prior_conclusions:
                if not isinstance(old, dict):
                    kept.append(old)
                    continue
                old_docs = {
                    str(d).strip().lower()
                    for d in (old.get("based_on_documents") or [])
                    if d
                }
                if target_docs and old_docs & target_docs:
                    continue
                kept.append(old)
            prior_conclusions = kept
            base["conclusions"] = kept
        _dedupe_append(base["conclusions"], item, key_fn=_conclusion_key)

    for item in add.get("unresolved") or []:
        text = item if isinstance(item, str) else (item or {}).get("text") if isinstance(item, dict) else None
        if text:
            _dedupe_append(
                base["unresolved"],
                str(text).strip(),
                key_fn=lambda x: _norm_key(x if isinstance(x, str) else (x or {}).get("text")),
            )
    for item in add.get("source_refs") or []:
        _dedupe_append(base["source_refs"], item, key_fn=_source_key)

    if add.get("legacy_prose") and not base.get("legacy_prose"):
        base["legacy_prose"] = add["legacy_prose"]

    return base


def format_structured_memory_for_prompt(memory: Dict[str, Any]) -> str:
    """Human-readable memory block for LLM prompts (not authoritative evidence)."""
    lines = [
        _COMPACT_MARKER,
        "NOTE: This block is conversational continuity only. It is NOT verified "
        "document evidence. Document-specific claims require retrieved chunks.",
    ]
    obj = str(memory.get("objective") or "").strip()
    if obj:
        lines.append(f"Conversation objective: {obj}")

    docs = memory.get("documents") or []
    if docs:
        lines.append("Documents discussed:")
        for d in docs:
            if isinstance(d, dict):
                name = d.get("filename") or d.get("document_id") or "unknown"
                pages = d.get("pages") or []
                page_s = f" pages={pages}" if pages else ""
                did = f" id={d.get('document_id')}" if d.get("document_id") else ""
                lines.append(f"- {name}{did}{page_s}")
            else:
                lines.append(f"- {d}")

    for bucket in memory.get("findings_by_document") or []:
        if not isinstance(bucket, dict):
            continue
        name = bucket.get("filename") or bucket.get("document_id") or "unknown"
        lines.append(f"Findings — {name}:")
        for finding in bucket.get("findings") or []:
            if isinstance(finding, dict):
                text = finding.get("text") or ""
                page = finding.get("page")
                page_s = f" (p.{page})" if page not in (None, "") else ""
                lines.append(f"- {text}{page_s}")
            else:
                lines.append(f"- {finding}")

    nums = memory.get("numerical_values") or []
    if nums:
        lines.append("Numerical values (keep document identity):")
        for n in nums:
            if not isinstance(n, dict):
                lines.append(f"- {n}")
                continue
            unit = f" {n.get('unit')}" if n.get("unit") else ""
            meaning = n.get("meaning") or ""
            src = n.get("filename") or n.get("document_id") or "unknown"
            page = f" p.{n.get('page')}" if n.get("page") not in (None, "") else ""
            lines.append(
                f"- {n.get('value')}{unit} — {meaning} [{src}{page}]"
            )

    excs = memory.get("exceptions_conditions") or []
    if excs:
        lines.append("Exceptions / conditions:")
        for e in excs:
            if isinstance(e, dict):
                src = e.get("filename") or ""
                page = f" p.{e.get('page')}" if e.get("page") not in (None, "") else ""
                lines.append(f"- {e.get('text')} [{src}{page}]".strip())
            else:
                lines.append(f"- {e}")

    comps = memory.get("comparisons") or []
    if comps:
        lines.append("Cross-document comparisons:")
        for c in comps:
            if isinstance(c, dict):
                docs_s = ", ".join(str(x) for x in (c.get("documents") or []) if x)
                status = c.get("status") or "unknown"
                lines.append(f"- ({status}) {c.get('claim')} [{docs_s}]")
            else:
                lines.append(f"- {c}")

    conclusions = memory.get("conclusions") or []
    if conclusions:
        lines.append("Previous conclusions (unverified until re-retrieved):")
        for c in conclusions:
            if isinstance(c, dict):
                docs_s = ", ".join(
                    str(x) for x in (c.get("based_on_documents") or []) if x
                )
                status = c.get("status") or "draft"
                suffix = f" [{docs_s}; {status}]" if docs_s or status else ""
                lines.append(f"- {c.get('text')}{suffix}")
            else:
                lines.append(f"- {c}")

    unresolved = memory.get("unresolved") or []
    if unresolved:
        lines.append("Unresolved questions:")
        for u in unresolved:
            text = u if isinstance(u, str) else (u or {}).get("text")
            if text:
                lines.append(f"- {text}")

    refs = memory.get("source_refs") or []
    if refs:
        lines.append("Source references:")
        for r in refs:
            if isinstance(r, dict):
                name = r.get("filename") or r.get("document_id") or "unknown"
                page = f" p.{r.get('page')}" if r.get("page") not in (None, "") else ""
                lines.append(f"- {name}{page}")
            else:
                lines.append(f"- {r}")

    legacy = str(memory.get("legacy_prose") or "").strip()
    if legacy:
        lines.append("Legacy memory notes:")
        lines.append(legacy[:2000])

    return "\n".join(lines)


def documents_mentioned_in_memory(memory_text: Optional[str]) -> List[str]:
    """Filenames / labels from structured memory for soft retrieval expansion."""
    scope = document_scope_from_memory(memory_text, purpose="general")
    return list(scope.get("filenames") or [])[:12]


def memory_text_from_history(
    chat_history: Optional[Sequence[Dict[str, Any]]],
) -> Optional[str]:
    """Return the compacted memory blob from prompt history, if present."""
    if not chat_history:
        return None
    for msg in chat_history:
        content = str((msg or {}).get("content") or "")
        if (msg or {}).get("_compacted_memory") or content.startswith(_COMPACT_MARKER):
            return content
    return None


def _add_name(names: List[str], seen: set, name: Any) -> None:
    raw = str(name or "").strip()
    if not raw:
        return
    key = raw.lower()
    if key in seen:
        return
    seen.add(key)
    names.append(raw)


def _add_id(ids: List[str], seen: set, doc_id: Any) -> None:
    raw = str(doc_id or "").strip()
    if not raw or raw.lower().endswith(".pdf"):
        # Filenames sometimes land in document_id; keep those as names only.
        return
    key = raw.lower()
    if key in seen:
        return
    seen.add(key)
    ids.append(raw)


def _doc_label(name: Any) -> str:
    return str(name or "").strip()


def _evidence_backed_doc_names(mem: Dict[str, Any]) -> List[str]:
    """Filenames that appear in evidence buckets (not the bare chip dump list).

    ``documents[]`` often absorbs attachment/citation chips. Findings, numbers,
    and exceptions are the primary signal that a file was discussed with content.
    Comparison/conclusion docs are included only when they overlap that set (or
    when the primary set is still empty).
    """
    primary: List[str] = []
    seen: set = set()

    def _take(bucket: List[str], name: Any) -> None:
        _add_name(bucket, seen, name)

    for bucket in mem.get("findings_by_document") or []:
        if isinstance(bucket, dict):
            _take(primary, bucket.get("filename"))
    for n in mem.get("numerical_values") or []:
        if isinstance(n, dict):
            _take(primary, n.get("filename"))
    for e in mem.get("exceptions_conditions") or []:
        if isinstance(e, dict):
            _take(primary, e.get("filename"))

    secondary_docs: List[str] = []
    for c in mem.get("comparisons") or []:
        if isinstance(c, dict):
            for d in c.get("documents") or []:
                label = _doc_label(d)
                if label:
                    secondary_docs.append(label)
    for c in mem.get("conclusions") or []:
        if isinstance(c, dict):
            for d in c.get("based_on_documents") or []:
                label = _doc_label(d)
                if label:
                    secondary_docs.append(label)

    if primary:
        primary_l = {n.lower() for n in primary}
        for label in secondary_docs:
            if label.lower() in primary_l:
                _take(primary, label)
        return primary

    out: List[str] = []
    seen = set()
    for label in secondary_docs:
        _add_name(out, seen, label)
    return out


def _intersect_with_evidence(
    filenames: List[str],
    doc_ids: List[str],
    evidence: Sequence[str],
) -> Dict[str, List[str]]:
    """When evidence-backed names exist, keep only scope names that match them."""
    if not evidence or not filenames:
        return {"filenames": filenames[:20], "document_ids": doc_ids[:20]}
    evidence_l = {e.lower() for e in evidence if e}
    kept = [n for n in filenames if n.lower() in evidence_l]
    if not kept:
        # Conclusion/comparison buckets were off-topic relative to evidence —
        # fall back to the evidence-backed set itself.
        return {"filenames": list(evidence)[:20], "document_ids": []}
    kept_l = {n.lower() for n in kept}
    kept_ids = [
        d
        for d in doc_ids
        if d.lower() in kept_l or (not str(d).lower().endswith(".pdf"))
    ]
    return {"filenames": kept[:20], "document_ids": kept_ids[:20]}


def document_scope_from_memory(
    memory_text: Optional[str],
    *,
    purpose: str = "general",
) -> Dict[str, List[str]]:
    """Preferred document filenames/ids for retrieval, scoped by question purpose.

    ``purpose``:
      - ``conclusion`` / ``comparison`` → comparisons + conclusions, intersected
        with evidence-backed docs when those exist
      - ``numerical`` → numerical_values (then findings), never bare chip dumps first
      - ``general`` → findings/numbers/comparisons/conclusions (not bare chip dumps)

    No domain-specific filename allow/deny lists — scoping is structural only.
    """
    mem = parse_structured_memory(memory_text)
    filenames: List[str] = []
    doc_ids: List[str] = []
    seen_n: set = set()
    seen_i: set = set()
    purpose_l = (purpose or "general").strip().lower()
    evidence = _evidence_backed_doc_names(mem)

    def _take_filename(name: Any, doc_id: Any = None) -> None:
        _add_name(filenames, seen_n, name)
        _add_id(doc_ids, seen_i, doc_id)

    if purpose_l in {"conclusion", "comparison", "compare"}:
        for c in mem.get("comparisons") or []:
            if not isinstance(c, dict):
                continue
            for d in c.get("documents") or []:
                _take_filename(d)
        for c in mem.get("conclusions") or []:
            if not isinstance(c, dict):
                continue
            for d in c.get("based_on_documents") or []:
                _take_filename(d)
        scoped = _intersect_with_evidence(filenames, doc_ids, evidence)
        if scoped["filenames"]:
            return scoped
        # Fall back to findings/numbers path.
        purpose_l = "general"
        filenames = []
        doc_ids = []
        seen_n = set()
        seen_i = set()

    if purpose_l == "numerical":
        for n in mem.get("numerical_values") or []:
            if isinstance(n, dict):
                _take_filename(n.get("filename"), n.get("document_id"))
        if not filenames:
            for bucket in mem.get("findings_by_document") or []:
                if isinstance(bucket, dict):
                    _take_filename(bucket.get("filename"), bucket.get("document_id"))
        if filenames:
            return {"filenames": filenames[:20], "document_ids": doc_ids[:20]}
        purpose_l = "general"

    if purpose_l == "general" or not filenames:
        for bucket in mem.get("findings_by_document") or []:
            if isinstance(bucket, dict):
                _take_filename(bucket.get("filename"), bucket.get("document_id"))
        for n in mem.get("numerical_values") or []:
            if isinstance(n, dict):
                _take_filename(n.get("filename"), n.get("document_id"))
        for c in mem.get("comparisons") or []:
            if isinstance(c, dict):
                for d in c.get("documents") or []:
                    _take_filename(d)
        for c in mem.get("conclusions") or []:
            if isinstance(c, dict):
                for d in c.get("based_on_documents") or []:
                    _take_filename(d)
        for e in mem.get("exceptions_conditions") or []:
            if isinstance(e, dict):
                _take_filename(e.get("filename"), e.get("document_id"))
        if filenames and evidence:
            scoped = _intersect_with_evidence(filenames, doc_ids, evidence)
            if scoped["filenames"]:
                return scoped
        # Only if still empty, use the documents list (may include chip noise).
        if not filenames:
            for d in mem.get("documents") or []:
                if isinstance(d, dict):
                    _take_filename(d.get("filename"), d.get("document_id"))
                else:
                    _take_filename(d)

    # Prompt-formatted memory (no JSON) lands in legacy_prose — recover .pdf names.
    if not filenames:
        legacy = str(mem.get("legacy_prose") or memory_text or "")
        for name in re.findall(r"[\w.\-]+\.pdf", legacy, flags=re.I):
            _take_filename(name)

    return {"filenames": filenames[:20], "document_ids": doc_ids[:20]}


def conclusions_from_memory(memory_text: Optional[str]) -> List[Dict[str, Any]]:
    """Structured prior conclusions for historical-recall prompts."""
    mem = parse_structured_memory(memory_text)
    evidence = _evidence_backed_doc_names(mem)
    evidence_l = {e.lower() for e in evidence}
    out: List[Dict[str, Any]] = []

    def _docs_grounded(docs: Sequence[Any]) -> bool:
        labels = [_doc_label(d) for d in docs if _doc_label(d)]
        if not labels:
            return not evidence_l
        if not evidence_l:
            return True
        return any(label.lower() in evidence_l for label in labels)

    def _append_conclusion(item: Dict[str, Any]) -> None:
        text = str(item.get("text") or "").strip()
        if not text:
            return
        docs = [str(d) for d in (item.get("based_on_documents") or []) if d]
        # Skip conversation-meta lines mistakenly stored as conclusions.
        if re.search(r"\bfirst message in this conversation\b", text, re.I):
            return
        if docs and not _docs_grounded(docs):
            return
        out.append(item)

    for c in mem.get("conclusions") or []:
        if isinstance(c, dict):
            _append_conclusion(c)
        elif isinstance(c, str) and c.strip():
            _append_conclusion(
                {"text": c.strip(), "based_on_documents": [], "status": "draft"}
            )
    for c in mem.get("comparisons") or []:
        if isinstance(c, dict) and str(c.get("claim") or "").strip():
            docs = list(c.get("documents") or [])
            if docs and not _docs_grounded(docs):
                continue
            _append_conclusion(
                {
                    "text": str(c.get("claim")).strip(),
                    "based_on_documents": docs,
                    "status": str(c.get("status") or "unknown"),
                    "kind": "comparison",
                }
            )

    # If evidence exists but every stored conclusion was ungrounded, steer the
    # prompt toward the evidence-backed documents without inventing domain claims.
    if not out and evidence:
        out.append(
            {
                "text": (
                    "Earlier discussion was grounded in these documents: "
                    f"{', '.join(evidence[:6])}. Restate the prior comparison or "
                    "conclusion using those sources; do not replace it with "
                    "unrelated retrieved content."
                ),
                "based_on_documents": list(evidence[:6]),
                "status": "draft",
                "kind": "comparison",
            }
        )
    return out


def format_conclusions_for_prompt(memory_text: Optional[str]) -> str:
    """Render recorded conclusions/comparisons as authoritative chat memory."""
    items = conclusions_from_memory(memory_text)
    if not items:
        return ""
    lines = [
        "Historically recorded conversation conclusions "
        "(prioritize these over unrelated retrieved chunks; verify with evidence "
        "from the listed documents only):"
    ]
    for item in items:
        docs = ", ".join(str(d) for d in (item.get("based_on_documents") or []) if d)
        status = item.get("status") or "draft"
        kind = item.get("kind") or "conclusion"
        suffix = f" [{kind}; {status}" + (f"; docs={docs}" if docs else "") + "]"
        lines.append(f"- {item.get('text')}{suffix}")
    return "\n".join(lines)


def _extract_doc_refs(messages: Sequence[Dict[str, Any]]) -> List[str]:
    refs: List[str] = []
    seen = set()
    for msg in messages:
        sources = msg.get("sources")
        chunks: List[Any] = []
        if isinstance(sources, dict):
            chunks = sources.get("chunks") or sources.get("sources") or []
        elif isinstance(sources, list):
            chunks = sources
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            doc_id = str(chunk.get("document_id") or "").strip()
            filename = str(chunk.get("filename") or "").strip()
            page = chunk.get("page")
            label = filename or doc_id
            if not label:
                continue
            key = f"{doc_id}:{filename}:{page}"
            if key in seen:
                continue
            seen.add(key)
            if page not in (None, ""):
                refs.append(f"{label} (p.{page})" + (f" id={doc_id}" if doc_id else ""))
            else:
                refs.append(label + (f" id={doc_id}" if doc_id else ""))
            if len(refs) >= 24:
                return refs
    return refs


def _doc_ref_dicts(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Structured source refs from message source chips."""
    out: List[Dict[str, Any]] = []
    seen = set()
    for msg in messages:
        sources = msg.get("sources")
        chunks: List[Any] = []
        if isinstance(sources, dict):
            chunks = sources.get("chunks") or sources.get("sources") or []
        elif isinstance(sources, list):
            chunks = sources
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            doc_id = str(chunk.get("document_id") or "").strip() or None
            filename = str(chunk.get("filename") or "").strip()
            page = chunk.get("page")
            if not filename and not doc_id:
                continue
            key = _source_key(
                {"document_id": doc_id, "filename": filename, "page": page}
            )
            if key in seen:
                continue
            seen.add(key)
            entry: Dict[str, Any] = {"filename": filename or doc_id}
            if doc_id:
                entry["document_id"] = doc_id
            if page not in (None, ""):
                entry["page"] = page
            out.append(entry)
            if len(out) >= 40:
                return out
    return out


def _format_turns_for_summary(messages: Sequence[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for msg in messages:
        role = str(msg.get("role") or "user").lower()
        label = "User" if role == "user" else "Assistant"
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        # Keep more of assistant answers so numbers/citations survive extraction.
        limit = 2200 if role != "user" else 1500
        if len(content) > limit:
            content = content[: limit - 3].rstrip() + "..."
        lines.append(f"{label}: {content}")
        # Attach source chips so the delta extractor can bind facts to files.
        refs = []
        sources = msg.get("sources")
        chunks: List[Any] = []
        if isinstance(sources, dict):
            chunks = sources.get("chunks") or sources.get("sources") or []
        elif isinstance(sources, list):
            chunks = sources
        for chunk in chunks[:6]:
            if not isinstance(chunk, dict):
                continue
            fn = chunk.get("filename") or chunk.get("document_id")
            page = chunk.get("page")
            if fn:
                refs.append(f"{fn}" + (f" p.{page}" if page not in (None, "") else ""))
        if refs:
            lines.append(f"  Sources: {', '.join(refs)}")
    return "\n".join(lines)


def _build_delta_prompt(
    *,
    older_text: str,
    doc_refs: Sequence[str],
) -> str:
    """Ask the LLM for a JSON *delta* only — merge happens in code."""
    docs_block = (
        "Document references observed in these turns:\n"
        + "\n".join(f"- {r}" for r in doc_refs)
        + "\n\n"
        if doc_refs
        else ""
    )
    return (
        "Extract NEW conversation memory facts from the turns below as JSON only.\n"
        "Do NOT rewrite prior memory. Do NOT invent facts, doses, or citations.\n"
        "Every document-specific fact MUST include filename (and page when known).\n"
        "Never combine facts from different documents into one unqualified statement.\n"
        "Return a single JSON object with any of these keys "
        "(omit empty arrays/fields):\n"
        "{\n"
        '  "objective": "string",\n'
        '  "documents": [{"filename": "...", "document_id": "...", "pages": [1]}],\n'
        '  "findings_by_document": [{"filename": "...", "document_id": "...", '
        '"findings": [{"text": "...", "page": 1, "related_question": "..."}]}],\n'
        '  "numerical_values": [{"value": "...", "unit": "...", "meaning": "...", '
        '"filename": "...", "document_id": "...", "page": 1}],\n'
        '  "exceptions_conditions": [{"text": "...", "filename": "...", "page": 1}],\n'
        '  "comparisons": [{"documents": ["a.pdf", "b.pdf"], "claim": "...", '
        '"status": "agreed|differ|conflict|unknown"}],\n'
        '  "conclusions": [{"text": "...", "based_on_documents": ["a.pdf"], '
        '"status": "draft|supported", "supersedes": false}],\n'
        '  "unresolved": ["..."],\n'
        '  "source_refs": [{"filename": "...", "document_id": "...", "page": 1}]\n'
        "}\n\n"
        f"{docs_block}"
        f"Turns to extract from:\n{older_text}\n"
    )


def _summarize_with_llm(
    *,
    older_messages: Sequence[Dict[str, Any]],
    prior_summary: Optional[str],
    llm_provider: Optional[str],
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Extract a structured delta, merge into prior memory, return prompt text."""
    settings = get_settings()
    meta: Dict[str, Any] = {
        "api_calls": 0,
        "latency_ms": None,
        "estimated_cost_usd": None,
        "error": None,
        "structured": True,
    }
    older_text = _format_turns_for_summary(older_messages)
    prior_mem = parse_structured_memory(prior_summary)
    if not older_text.strip():
        if prior_summary:
            return format_structured_memory_for_prompt(prior_mem), meta
        return prior_summary, meta

    doc_refs = _extract_doc_refs(older_messages)
    prompt = _build_delta_prompt(older_text=older_text, doc_refs=doc_refs)
    max_tokens = int(
        getattr(settings, "CONTEXT_SUMMARY_MAX_TOKENS", None)
        or getattr(settings, "SUMMARY_MAX_TOKENS", 1024)
        or 1024
    )
    t0 = time.perf_counter()
    try:
        from app.rag.llm.agent import get_llm_client, llm_model_for_provider

        client = get_llm_client(llm_provider)
        model_override = (getattr(settings, "CONTEXT_COMPACTION_MODEL_ID", "") or "").strip()
        model = model_override or llm_model_for_provider(llm_provider)
        response = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            max_tokens=max_tokens,
            temperature=0.1,
        )
        meta["api_calls"] = 1
        meta["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        meta["model"] = model
        usage = getattr(client, "last_usage", None)
        if isinstance(usage, dict):
            meta["usage"] = usage
            try:
                from app.pricing import enrich_usage_with_pricing

                enriched = enrich_usage_with_pricing(
                    usage,
                    provider=(llm_provider or settings.default_llm_provider),
                    model_id=model,
                )
                meta["estimated_cost_usd"] = enriched.get("estimated_cost_usd")
            except Exception:
                pass
        content = None
        if response and getattr(response, "choices", None):
            message = getattr(response.choices[0], "message", None)
            content = getattr(message, "content", None)
        if not content or not str(content).strip():
            meta["error"] = "empty_summary"
            return None, meta

        delta = _extract_json_object(str(content))
        if delta is None:
            # Model returned prose — keep as legacy delta rather than fail hard.
            delta = {"legacy_prose": _strip_marker(str(content))}
            meta["structured_parse"] = False
        else:
            meta["structured_parse"] = True

        # Always fold observed source chips into the delta.
        chip_refs = _doc_ref_dicts(older_messages)
        if chip_refs:
            delta.setdefault("source_refs", [])
            if isinstance(delta["source_refs"], list):
                for ref in chip_refs:
                    _dedupe_append(delta["source_refs"], ref, key_fn=_source_key)
            delta.setdefault("documents", [])
            if isinstance(delta["documents"], list):
                for ref in chip_refs:
                    _dedupe_append(
                        delta["documents"],
                        {
                            "filename": ref.get("filename"),
                            "document_id": ref.get("document_id"),
                            "pages": [ref["page"]] if ref.get("page") not in (None, "") else [],
                        },
                        key_fn=_doc_entry_key,
                    )

        merged = merge_structured_memory(prior_mem, delta)
        # Persist JSON form in DB via serialize; prompt injection uses readable render.
        # Store readable render so existing consumers keep working, but include JSON
        # by serializing structured payload as the canonical stored summary.
        stored = serialize_structured_memory(merged)
        # For the in-prompt memory message, prefer the human-readable render.
        # Persistence uses `stored` (JSON). Callers that persist should use stored.
        meta["prompt_render"] = format_structured_memory_for_prompt(merged)
        return stored, meta
    except Exception as exc:
        meta["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        meta["error"] = str(exc)[:300]
        logger.warning("Context compaction summarization failed: %s", exc)
        return None, meta


def _fallback_digest(older_messages: Sequence[Dict[str, Any]]) -> str:
    """Non-LLM structured fallback so compaction failure never blanks history."""
    mem = empty_structured_memory()
    mem["objective"] = "Continued document-grounded Q&A."
    questions: List[str] = []
    for msg in older_messages:
        if str(msg.get("role") or "").lower() != "user":
            continue
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        snippet = content if len(content) <= 220 else content[:217].rstrip() + "..."
        questions.append(snippet)
        if len(questions) >= 40:
            break
    mem["unresolved"] = questions[:8]
    if questions:
        mem["conclusions"] = [
            {
                "text": f"User asked: {q}",
                "based_on_documents": [],
                "status": "draft",
            }
            for q in questions[:12]
        ]
    refs = _doc_ref_dicts(older_messages)
    mem["source_refs"] = refs
    for ref in refs:
        _dedupe_append(
            mem["documents"],
            {
                "filename": ref.get("filename"),
                "document_id": ref.get("document_id"),
                "pages": [ref["page"]] if ref.get("page") not in (None, "") else [],
            },
            key_fn=_doc_entry_key,
        )
    mem["legacy_prose"] = (
        "Fallback digest (summarizer unavailable). "
        "Retrieve documents for factual answers."
    )
    return serialize_structured_memory(mem)


def _needs_compaction(
    history_tokens: int,
    *,
    llm_provider: Optional[str],
) -> bool:
    settings = get_settings()
    if not bool(getattr(settings, "CONTEXT_COMPACTION_ENABLED", True)):
        return False
    threshold = float(getattr(settings, "CONTEXT_COMPACTION_THRESHOLD", 0.80) or 0.80)
    # Allow aggressive test/low budgets; keep a small floor so misconfig cannot
    # compact on every turn, and a ceiling so some headroom always remains.
    threshold = min(0.95, max(0.05, threshold))
    return utilization_ratio(history_tokens, llm_provider=llm_provider) >= threshold


def _summary_for_prompt(summary: Optional[str]) -> str:
    """Render stored summary (JSON or legacy) for injection into chat history."""
    if not summary:
        return ""
    mem = parse_structured_memory(summary)
    # If we only have legacy prose and no structured fields, keep original text.
    structured_hit = any(
        mem.get(k)
        for k in (
            "documents",
            "findings_by_document",
            "numerical_values",
            "comparisons",
            "conclusions",
            "exceptions_conditions",
            "source_refs",
        )
    )
    if structured_hit or mem.get("objective"):
        return format_structured_memory_for_prompt(mem)
    if mem.get("legacy_prose"):
        return f"{_COMPACT_MARKER}\n{mem['legacy_prose']}"
    return summary


def apply_compacted_history(
    messages: Sequence[Dict[str, Any]],
    *,
    summary: Optional[str],
    recent_limit: int,
) -> List[Dict[str, Any]]:
    """Replace older turns with a single memory message; keep recent verbatim."""
    cleaned = [m for m in messages if str(m.get("content") or "").strip()]
    if not cleaned:
        return []
    if not summary or len(cleaned) <= recent_limit:
        return list(cleaned)
    recent = list(cleaned[-recent_limit:])
    return [
        {
            "role": "assistant",
            "content": _summary_for_prompt(summary),
            "id": "compact:session-memory",
            "_compacted_memory": True,
        },
        *recent,
    ]


def maybe_compact_session_history(
    db: Session,
    *,
    user_id: str,
    session_id: str,
    messages: Sequence[Dict[str, Any]],
    llm_provider: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compact session history when over budget; return prompt-ready messages.

    Original DB messages are preserved. Failures leave history unchanged.
    """
    global _LAST_COMPACTION_STATS
    settings = get_settings()
    recent_limit = int(
        getattr(settings, "CONTEXT_RECENT_MESSAGES", None)
        or 12
    )
    recent_limit = max(4, recent_limit)

    cleaned = [dict(m) for m in messages if str(m.get("content") or "").strip()]
    tokens_before = count_messages_tokens(cleaned)
    budget = usable_input_budget_tokens(llm_provider=llm_provider)
    util = utilization_ratio(tokens_before, llm_provider=llm_provider)
    stats: Dict[str, Any] = {
        "enabled": bool(getattr(settings, "CONTEXT_COMPACTION_ENABLED", True)),
        "triggered": False,
        "tokens_before": tokens_before,
        "tokens_after": tokens_before,
        "usable_budget_tokens": budget,
        "utilization": round(util, 4),
        "threshold": float(getattr(settings, "CONTEXT_COMPACTION_THRESHOLD", 0.80) or 0.80),
        "compression_ratio": 1.0,
        "summarizer": {},
        "incremental": False,
        "error": None,
    }

    if not cleaned:
        _LAST_COMPACTION_STATS = stats
        return [], stats

    from app.models import ChatSession

    session = (
        db.query(ChatSession)
        .filter(ChatSession.id == session_id, ChatSession.user_id == user_id)
        .first()
    )
    existing_summary = (
        str(getattr(session, "context_summary", None) or "").strip() if session else ""
    )
    watermark = (
        str(getattr(session, "context_summary_upto_message_id", None) or "").strip()
        if session
        else ""
    )

    # Already compacted: reuse stored summary unless new older tail needs update.
    if existing_summary and not _needs_compaction(tokens_before, llm_provider=llm_provider):
        # Still prefer injecting stored memory when it exists and there are many turns.
        if len(cleaned) > recent_limit and watermark:
            out = apply_compacted_history(
                cleaned, summary=existing_summary, recent_limit=recent_limit
            )
            tokens_after = count_messages_tokens(out)
            stats["tokens_after"] = tokens_after
            stats["compression_ratio"] = round(
                tokens_after / max(1, tokens_before), 4
            )
            stats["reused_summary"] = True
            _LAST_COMPACTION_STATS = stats
            return out, stats
        _LAST_COMPACTION_STATS = stats
        return cleaned, stats

    if not _needs_compaction(tokens_before, llm_provider=llm_provider):
        _LAST_COMPACTION_STATS = stats
        return cleaned, stats

    if len(cleaned) <= recent_limit:
        _LAST_COMPACTION_STATS = stats
        return cleaned, stats

    stats["triggered"] = True
    older = cleaned[:-recent_limit]
    recent = cleaned[-recent_limit:]

    # Incremental: only summarize messages after the watermark when possible.
    to_summarize = older
    prior_summary = existing_summary or None
    if watermark and existing_summary:
        idx = next(
            (
                i
                for i, m in enumerate(older)
                if str(m.get("id") or "") == watermark
            ),
            None,
        )
        if idx is not None and idx + 1 < len(older):
            to_summarize = older[idx + 1 :]
            stats["incremental"] = True
        elif idx is not None and idx + 1 >= len(older):
            # Nothing new beyond watermark — reuse.
            out = apply_compacted_history(
                cleaned, summary=existing_summary, recent_limit=recent_limit
            )
            tokens_after = count_messages_tokens(out)
            stats["tokens_after"] = tokens_after
            stats["compression_ratio"] = round(
                tokens_after / max(1, tokens_before), 4
            )
            stats["reused_summary"] = True
            _LAST_COMPACTION_STATS = stats
            return out, stats

    lock = _session_lock(str(session_id))
    if not lock.acquire(blocking=False):
        # Another request is compacting — use existing summary or raw history.
        stats["error"] = "compaction_in_progress"
        if existing_summary:
            out = apply_compacted_history(
                cleaned, summary=existing_summary, recent_limit=recent_limit
            )
            stats["tokens_after"] = count_messages_tokens(out)
            _LAST_COMPACTION_STATS = stats
            return out, stats
        _LAST_COMPACTION_STATS = stats
        return cleaned, stats

    try:
        # Re-read session under lock for optimistic concurrency.
        if session is not None:
            db.refresh(session)
            existing_summary = str(session.context_summary or "").strip()
            prior_version = int(session.context_summary_version or 0)
            prior_summary = existing_summary or prior_summary
        else:
            prior_version = 0

        # Always merge into prior when present; extract delta from to_summarize only.
        if prior_summary and to_summarize is not older:
            stats["incremental"] = True

        summary, sum_meta = _summarize_with_llm(
            older_messages=to_summarize,
            prior_summary=prior_summary,
            llm_provider=llm_provider,
        )
        stats["summarizer"] = sum_meta
        if not summary:
            # Fallback merges into prior when possible.
            fb = _fallback_digest(to_summarize or older)
            if prior_summary:
                summary = serialize_structured_memory(
                    merge_structured_memory(
                        parse_structured_memory(prior_summary),
                        parse_structured_memory(fb),
                    )
                )
            else:
                summary = fb
            stats["summarizer"]["fallback_digest"] = True

        upto_id = str(older[-1].get("id") or "") or None
        prompt_summary = _summary_for_prompt(summary)
        tokens_after_estimate = count_tokens(prompt_summary) + count_messages_tokens(recent)

        if session is not None:
            # Skip write if another worker already advanced the version/watermark.
            current_version = int(session.context_summary_version or 0)
            if current_version != prior_version and str(
                session.context_summary_upto_message_id or ""
            ) == str(upto_id or ""):
                summary = str(session.context_summary or summary)
            else:
                session.context_summary = summary
                session.context_summary_version = current_version + 1
                session.context_summary_upto_message_id = upto_id
                session.context_summary_message_count = len(older)
                session.context_tokens_before = tokens_before
                session.context_tokens_after = tokens_after_estimate
                session.context_summary_updated_at = datetime.now(timezone.utc)
                try:
                    db.commit()
                except Exception as exc:
                    db.rollback()
                    stats["error"] = f"persist_failed:{exc}"[:240]
                    logger.warning("Failed to persist context summary: %s", exc)

        out = apply_compacted_history(
            cleaned, summary=summary, recent_limit=recent_limit
        )
        tokens_after = count_messages_tokens(out)
        stats["tokens_after"] = tokens_after
        stats["compression_ratio"] = round(tokens_after / max(1, tokens_before), 4)
        _LAST_COMPACTION_STATS = stats
        logger.info(
            "Context compacted session=%s tokens %s→%s util=%.2f ratio=%.3f",
            session_id,
            tokens_before,
            tokens_after,
            util,
            stats["compression_ratio"],
        )
        return out, stats
    finally:
        lock.release()


def format_compaction_debug(stats: Dict[str, Any]) -> str:
    """Compact one-line debug string for logs/traces."""
    try:
        return json.dumps(
            {
                "triggered": stats.get("triggered"),
                "tokens_before": stats.get("tokens_before"),
                "tokens_after": stats.get("tokens_after"),
                "utilization": stats.get("utilization"),
                "compression_ratio": stats.get("compression_ratio"),
                "incremental": stats.get("incremental"),
                "error": stats.get("error"),
            },
            sort_keys=True,
        )
    except Exception:
        return str(stats)
