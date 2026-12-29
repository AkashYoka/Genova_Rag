"""
Two-stage retrieval: hybrid (vector + BM25 via RRF) + optional cross-encoder.

Verified settings (config.py):
  TOP_K_RETRIEVAL = 20
  TOP_K_RERANK = 8
  USE_HYBRID_SEARCH = True
  RRF_K = 60
  RERANKER_ENABLED = True   (default → Bedrock Cohere Rerank 3.5; False → sort+slice)

Caller: ``agent._generate_answer_direct`` / ``_generate_answer_stream_direct``
  retrieve(query=question, user_id=..., document_id=..., top_k=TOP_K_RERANK or None)

Common example question:
  "According to the schedule table, what value applies for the
   stated patient parameters?"
"""
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from typing import List, Dict, Any, Optional, Sequence, Set, Tuple

# Eager numpy import: hybrid retrieve overlaps Chroma + BM25 in threads;
# a cold concurrent numpy import races into `numpy._typing` circular failures.
import numpy  # noqa: F401

from app.config import get_settings
from app.rag.embeddings.embeddings import embed_query
from app.rag.utils.tracing import trace_function
from app.rag.vectordb.vectorstore import query_chunks
from app.rag.retrieval.reranker import get_reranker

logger = logging.getLogger(__name__)
settings = get_settings()
MAX_QUERY_VARIANTS = 4

# Last retrieve() stage timings (ms) for latency benches / traces.
_retrieve_timings: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
    "retrieve_timings", default=None
)


def get_last_retrieve_timings() -> Optional[Dict[str, Any]]:
    """Return stage timings from the most recent ``retrieve`` in this context."""
    return _retrieve_timings.get()


def _ms_since(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 2)


def _exclude_soft_deleted_chunks(
    chunks: List[Dict[str, Any]],
    user_id: str,
) -> List[Dict[str, Any]]:
    """Drop chunks whose document is in Trash (soft-deleted).

    Only documents explicitly marked ``is_deleted=True`` are excluded. Missing
    SQL rows (e.g. ephemeral demo indexes) are kept so retrieval still works
    when vectors exist but the metadata row is absent.
    """
    if not chunks:
        return chunks
    doc_ids = {
        str(chunk.get("document_id"))
        for chunk in chunks
        if chunk.get("document_id")
    }
    if not doc_ids:
        return chunks
    try:
        from app.database import SessionLocal
        from app.models import Document

        db = SessionLocal()
        try:
            deleted = {
                str(row[0])
                for row in db.query(Document.id)
                .filter(
                    Document.user_id == user_id,
                    Document.id.in_(list(doc_ids)),
                    Document.is_deleted.is_(True),
                )
                .all()
            }
        finally:
            db.close()
    except Exception as exc:
        logger.warning("Could not filter soft-deleted chunks: %s", exc)
        return chunks
    if not deleted:
        return chunks
    return [
        chunk
        for chunk in chunks
        if str(chunk.get("document_id") or "") not in deleted
    ]




# ── RRF core ─────────────────────────────────────────────────────────────────

def rrf_merge(
    vector_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    k: int = 60,
) -> List[Dict[str, Any]]:
    """Fuse two ranked lists with Reciprocal Rank Fusion.

    Formula (exact in loop): ``rrf_scores[key] += 1.0 / (k + rank)`` with rank
    1-based. Same chunk in both lists accumulates both terms.

    Dedup key order: ``id`` or ``chunk_id`` if set; else
    ``document_id|page|text[:200]``.

    Exact example (ILLUSTRATIVE ranks; k=60 verified default)
    ---------------------------------------------------------
    vector_results[0] = schedule-table chunk (id=..._42)  # rank 1
    bm25_results[2]   = same id                           # rank 3
    rrf = 1/(60+1) + 1/(60+3) ≈ 0.016393 + 0.015873 ≈ 0.032266
    OUT chunk includes ``rrf_score`` rounded to 6 decimals.

    retrieve then does: ``chunk["score"] = chunk.pop("rrf_score")``.

    Why RRF: vector similarity ~0–1 vs BM25 raw ~1–10 — ranks are comparable.
    """
    rrf_scores: Dict[str, float] = {}
    chunk_store: Dict[str, Dict[str, Any]] = {}

    def _key(chunk: Dict[str, Any]) -> str:
        """Stable deduplication key — prefer explicit IDs, fall back to content hash."""
        for field in ("id", "chunk_id"):
            if chunk.get(field):
                return str(chunk[field])
        text = str(chunk.get("text", ""))
        return "|".join([
            str(chunk.get("document_id", "")),
            str(chunk.get("page", "")),
            text[:200],
        ])

    def _accumulate(results: List[Dict[str, Any]]) -> None:
        for rank, chunk in enumerate(results, start=1):
            key = _key(chunk)
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank)
            if key not in chunk_store or chunk.get("score", 0) > chunk_store[key].get("score", 0):
                chunk_store[key] = chunk

    _accumulate(vector_results)
    _accumulate(bm25_results)

    merged = []
    for key, rrf_score in sorted(rrf_scores.items(), key=lambda t: t[1], reverse=True):
        chunk = chunk_store[key].copy()
        chunk["rrf_score"] = round(rrf_score, 6)
        merged.append(chunk)

    return merged


# ── Query helpers ─────────────────────────────────────────────────────────────

def _number_spans(text: str) -> List[Tuple[float, int, int, str]]:
    """Parse numeric spans, joining thousands separators (``1,200`` → 1200).

    Character lexer only — no vocabulary. Returns (value, start, end, written).
    """
    s = text or ""
    out: List[Tuple[float, int, int, str]] = []
    i = 0
    n = len(s)
    while i < n:
        if not s[i].isdigit():
            i += 1
            continue
        start = i
        j = i
        while j < n and s[j].isdigit():
            j += 1
        written = s[i:j]
        # Join ``,ddd`` thousands groups (exactly three digits each).
        while j < n and s[j] == ",":
            k = j + 1
            while k < n and s[k].isdigit():
                k += 1
            if k - (j + 1) != 3:
                break
            written += s[j + 1 : k]
            j = k
        end = j
        if j < n and s[j] == "." and j + 1 < n and s[j + 1].isdigit():
            k = j + 1
            while k < n and s[k].isdigit():
                k += 1
            written = written + "." + s[j + 1 : k]
            end = k
            j = k
        i = j
        try:
            out.append((float(written), start, end, written))
        except ValueError:
            pass
    return out


def _query_number_strings(text: str) -> List[str]:
    """Digit tokens only (no vocabulary lists); keeps thousands groups intact."""
    return [w for _v, _a, _b, w in _number_spans(text)]


def _normalize_thousands_in_text(text: str) -> str:
    """Rewrite ``1,200`` → ``1200`` so downstream parsers see one number."""
    spans = _number_spans(text)
    if not spans:
        return text
    parts: List[str] = []
    last = 0
    for _val, start, end, written in spans:
        parts.append(text[last:start])
        # Emit plain digits/decimals (no thousands commas).
        parts.append(written)
        last = end
    parts.append(text[last:])
    return "".join(parts)


def _query_content_tokens(text: str) -> Set[str]:
    """Alphabetic tokens length ≥ 3 — no stopword / cue vocabulary."""
    return {t for t in "".join(ch.lower() if ch.isalpha() else " " for ch in (text or "")).split() if len(t) >= 3}


def _numeric_query_variants(query: str) -> List[str]:
    """Extra search strings from the question's own numbers + content words.

    Only tokens from the query — no canned cue phrases.
    Long questions already embed the numbers in prose/BM25, so skip expansion
    (avoids 2–3× sequential embed+hybrid cost on clinical narratives).
    """
    q = query.strip()
    nums = _query_number_strings(q)
    if not q or len(nums) < 2:
        return []
    if len(q) >= 120:
        return []
    variants: List[str] = [" ".join(nums[:8])]
    topic_tokens = sorted(_query_content_tokens(q))[:8]
    if topic_tokens:
        variants.append(" ".join(topic_tokens + nums[:4]))
    return variants


def _prev_word(text: str, index: int) -> str:
    """Alphabetic word immediately before ``index`` (for bigram protection)."""
    i = index - 1
    while i >= 0 and not text[i].isalnum():
        i -= 1
    end = i + 1
    while i >= 0 and text[i].isalpha():
        i -= 1
    return text[i + 1 : end].lower()


def _caption_number_bigrams(caption: str) -> Set[Tuple[str, float]]:
    """(prev_word, number) pairs from caption — structural ids without vocab."""
    out: Set[Tuple[str, float]] = set()
    for val, start, _end, _w in _number_spans(caption or ""):
        prev = _prev_word(caption or "", start)
        if prev:
            out.add((prev, val))
    return out


def transform_query(
    query: str,
    *,
    allow_llm_rewrite: bool = False,
) -> List[str]:
    """Expand one question into ≤ MAX_QUERY_VARIANTS (4) search strings.

    LLM paraphrases are **disabled by default** (``allow_llm_rewrite=False``).
    ``retrieve`` only enables them as a fallback when the top-1 hybrid RRF
    score falls below ``TABLE_RAG_REWRITE_FALLBACK_THRESHOLD``.

    Numeric variants (from the question itself) are always considered.
    Blank strip → ``[]``.
    """
    original_query = query.strip()
    if not original_query:
        return []

    numeric_variants = _numeric_query_variants(original_query)

    generated_queries: List[str] = []
    rewrite_enabled = bool(
        allow_llm_rewrite
        or getattr(settings, "TABLE_RAG_QUERY_REWRITE_ENABLED", False)
    )
    if rewrite_enabled:
        try:
            generated_queries = _generate_query_variants(original_query)
        except Exception as e:
            logger.warning(
                "Query transformation failed, using original query only: %s", e
            )
            generated_queries = []

    return _dedupe_queries(
        [original_query, *numeric_variants, *generated_queries]
    )[:MAX_QUERY_VARIANTS]


def _generate_query_variants(query: str) -> List[str]:
    """Ask configured chat LLM for exactly 3 JSON-array paraphrases.

    Exact client selection
    ----------------------
    if settings.uses_ollama_llm:
        client = get_llm_client()  # OllamaChatClient, model settings.LLM_MODEL
                                  # default "qwen2.5:3b"
      except → log "Query rewrite skipped"; return []
    Other providers (bedrock, huggingface) use the same provider-aware client.

    Exact call
    ----------
    client.chat_completion(
      messages=[system rewriter, user prompt with query],
      model=settings.LLM_MODEL,
      max_tokens=256,
      temperature=0.3,
    )
    → _parse_query_variants(content)[:3]

    ILLUSTRATIVE model output string:
      '["schedule table lookup?", "...", "..."]'

    Fallback: no choices / bad parse → fewer or empty variants (original still kept).
    """
    # The provider-aware client handles Ollama, Bedrock, and HuggingFace.
    try:
        from app.rag.llm.agent import get_llm_client
        client = get_llm_client()
    except Exception as exc:
        logger.warning("Query rewrite skipped (%s): %s", settings.LLM_PROVIDER, exc)
        return []

    prompt = (
        "Generate exactly 3 semantic variations of the user question below. "
        "Each variation must preserve the original meaning but use different "
        "vocabulary, phrasing, or sentence structure to improve document retrieval coverage. "
        "Do NOT add new topics or change the intent. "
        "Return ONLY a JSON array of 3 strings, with no extra text, markdown, or explanation.\n\n"
        f"User question: {query}\n\n"
        'Example output: ["variation one", "variation two", "variation three"]'
    )

    # Use the provider-correct model id. Passing settings.LLM_MODEL (Ollama id)
    # into Bedrock Converse causes ValidationException and aborts rewrite.
    from app.rag.llm.agent import llm_model_for_provider

    rewrite_model = llm_model_for_provider()
    response = client.chat_completion(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a query rewriter for a RAG retrieval system. "
                    "You output only valid JSON arrays of strings, nothing else."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        model=rewrite_model,
        max_tokens=256,
        temperature=0.3,
    )

    if not response.choices:
        return []

    content = response.choices[0].message.content or ""
    variants = _parse_query_variants(content)

    # Cap at 3 variants as requested — the original is added by transform_query
    return variants[:3]


def _parse_query_variants(content: str) -> List[str]:
    """Parse rewrite LLM output: JSON list, embedded ``[...]``, or bullet lines.

    Exact example
    -------------
    IN:  '["alpha", "beta", "gamma"]' → ["alpha","beta","gamma"]
    IN:  'Sure:\\n["alpha", "beta"]' → regex extract → ["alpha","beta"]
    IN:  '- alpha\\n- beta' → ["alpha","beta"]
    """
    content = content.strip()
    if not content:
        return []

    parsed = _try_parse_query_json(content)
    if parsed is not None:
        return parsed

    match = re.search(r"\[[\s\S]*\]", content)
    if match:
        parsed = _try_parse_query_json(match.group(0))
        if parsed is not None:
            return parsed

    queries = []
    for line in content.splitlines():
        cleaned = re.sub(r"^\s*[-*\d.)]+\s*", "", line).strip().strip('"')
        if cleaned:
            queries.append(cleaned)
    return queries


def _try_parse_query_json(content: str) -> Optional[List[str]]:
    """json.loads helper; accepts list or ``{"queries": [...]}``.

    Exact example
    -------------
    '["a","b"]' → ["a","b"]
    '{"queries":["a"]}' → ["a"]
    'not-json' → None
    '[1,2]' → []  (non-strings dropped → empty list, not None)
    """
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return None

    if isinstance(parsed, dict):
        parsed = parsed.get("queries", [])

    if not isinstance(parsed, list):
        return []

    return [item.strip() for item in parsed if isinstance(item, str) and item.strip()]


def _dedupe_queries(queries: List[str]) -> List[str]:
    """Case-insensitive dedupe after collapsing internal whitespace.

    Exact example
    -------------
    IN:  [_EX_Q, _EX_Q.upper(), "  other  q  "]
    OUT: [_EX_Q, "other q"]  # first casing kept
    """
    deduped = []
    seen = set()
    for query in queries:
        normalized = " ".join(query.split())
        key = normalized.lower()
        if normalized and key not in seen:
            seen.add(key)
            deduped.append(normalized)
    return deduped


def _merge_candidates(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Dedupe across query variants; prefer chunk id, else doc|page|text[:200].

    Exact example
    -------------
    Variant A and B both retrieve id ..._42 → one entry with higher score kept.
    """
    merged: Dict[str, Dict[str, Any]] = {}
    for candidate in candidates:
        candidate_copy = dict(candidate)
        cid = candidate_copy.get("id") or candidate_copy.get("chunk_id")
        if cid:
            key = f"id:{cid}"
        else:
            key = "|".join(
                [
                    str(candidate_copy.get("document_id", "")),
                    str(candidate_copy.get("page", "")),
                    str(candidate_copy.get("text", ""))[:200],
                ]
            )
        existing = merged.get(key)
        if existing is None or candidate_copy.get("score", 0) > existing.get("score", 0):
            merged[key] = candidate_copy
    return list(merged.values())


def _text_fingerprint(text: str, *, chars: int = 160) -> str:
    """Normalize prose for near-duplicate detection across similar PDFs."""
    normalized = re.sub(r"\s+", " ", (text or "").strip().lower())
    normalized = re.sub(r"[^\w\s]", "", normalized)
    return normalized[: max(32, int(chars or 160))]


def _diversify_cross_doc(
    chunks: List[Dict[str, Any]],
    *,
    final_k: int,
    max_per_document: int = 3,
    dedupe_chars: int = 160,
    enabled: bool = True,
) -> List[Dict[str, Any]]:
    """Keep high-score hits while limiting near-dups and per-document crowding.

    Runs after cross-encoder rerank (or score sort) so relevance order is
    preserved while whole-corpus boilerplate cannot fill the entire context.
    """
    if not chunks or final_k <= 0:
        return []
    ordered = sorted(
        chunks,
        key=lambda x: float(x.get("rerank_score", x.get("score", 0)) or 0),
        reverse=True,
    )
    if not enabled:
        return ordered[:final_k]

    selected: List[Dict[str, Any]] = []
    seen_ids: set = set()
    seen_fps: set = set()
    per_doc: Dict[str, int] = {}
    max_per = max(1, int(max_per_document or 1))

    for chunk in ordered:
        if len(selected) >= final_k:
            break
        cid = chunk.get("id")
        if cid is not None and cid in seen_ids:
            continue
        doc_id = str(chunk.get("document_id") or "")
        if doc_id and per_doc.get(doc_id, 0) >= max_per:
            continue
        fp = _text_fingerprint(
            str(chunk.get("text") or ""), chars=dedupe_chars
        )
        if fp and fp in seen_fps:
            continue
        selected.append(chunk)
        if cid is not None:
            seen_ids.add(cid)
        if fp:
            seen_fps.add(fp)
        if doc_id:
            per_doc[doc_id] = per_doc.get(doc_id, 0) + 1

    # If diversity caps left slots empty, fill by score but still skip near-dups.
    if len(selected) < final_k:
        for chunk in ordered:
            if len(selected) >= final_k:
                break
            cid = chunk.get("id")
            if cid is not None and cid in seen_ids:
                continue
            fp = _text_fingerprint(
                str(chunk.get("text") or ""), chars=dedupe_chars
            )
            if fp and fp in seen_fps:
                continue
            selected.append(chunk)
            if cid is not None:
                seen_ids.add(cid)
            if fp:
                seen_fps.add(fp)
    return selected


def _chunk_index_from_id(chunk_id: Any) -> Optional[int]:
    if chunk_id is None:
        return None
    text = str(chunk_id)
    if "_" not in text:
        return None
    tail = text.rsplit("_", 1)[-1]
    if tail.isdigit():
        return int(tail)
    return None


def _needs_adjacent_expansion(chunk: Dict[str, Any]) -> bool:
    chunk_type = str(chunk.get("chunk_type") or chunk.get("content_type") or "").lower()
    if chunk_type in (
        "table",
        "table_card",
        "table_row_window",
        "table_summary",
        "table_interpretation",
        "table_row",
    ):
        return True
    text = str(chunk.get("text") or "")
    if re.search(r"(?i)\btable\s+\d+\b", text):
        return True
    if "table facts:" in text.lower() or "table card" in text.lower():
        return True
    return False


def _dedupe_table_hits_by_table_id(
    candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Collapse table_card / table_row_window hits to one chunk per table_id.

    Retains the highest RRF/score hit and unions matched ``row_indices`` as
    hints. Non-table chunks pass through unchanged. Runs *before* cross-encoder
    reranking and SQL hydrate.
    """
    if not candidates:
        return candidates
    table_kinds = {
        "table_card",
        "table_row_window",
        "table_summary",
        "table_interpretation",
        "table_row",
        "table",
    }
    best: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    passthrough: List[Dict[str, Any]] = []
    for chunk in candidates:
        chunk_type = str(
            chunk.get("chunk_type") or chunk.get("content_type") or ""
        ).lower()
        index_kind = str(chunk.get("index_kind") or "").lower()
        is_table = (
            chunk_type in table_kinds
            or index_kind in table_kinds
            or bool(chunk.get("table_id") and chunk.get("table_json"))
        )
        table_id = str(chunk.get("table_id") or "").strip()
        if not is_table or not table_id:
            passthrough.append(chunk)
            continue
        key = f"{chunk.get('document_id') or ''}:{table_id}"
        score = float(chunk.get("score") or chunk.get("rrf_score") or 0)
        hints: List[int] = []
        for raw in chunk.get("row_indices") or []:
            try:
                hints.append(int(raw))
            except (TypeError, ValueError):
                pass
        if chunk.get("row_index") is not None:
            try:
                hints.append(int(chunk["row_index"]))
            except (TypeError, ValueError):
                pass
        if key not in best:
            order.append(key)
            item = dict(chunk)
            if hints:
                item["row_indices"] = sorted(set(hints))
                item["row_index"] = item["row_indices"][0]
            best[key] = item
            continue
        prev = best[key]
        prev_score = float(prev.get("score") or prev.get("rrf_score") or 0)
        prev_hints = list(prev.get("row_indices") or [])
        merged_hints = sorted(set(prev_hints + hints))
        if score > prev_score:
            item = dict(chunk)
            if merged_hints:
                item["row_indices"] = merged_hints
                item["row_index"] = merged_hints[0]
            # Prefer card text when scores tie later; here score wins.
            best[key] = item
        else:
            if merged_hints:
                prev["row_indices"] = merged_hints
                prev["row_index"] = merged_hints[0]
    return [best[k] for k in order] + passthrough


_TABLE_CAPTION_RE = re.compile(
    r"(?im)^\s*((?:tables?|tbl\.?)\s+[0-9A-Z][^\n]{0,240})"
)


def _recover_chunk_caption(item: Dict[str, Any]) -> str:
    """Backfill caption for corpora indexed before caption metadata existed."""
    cap = str(item.get("caption") or item.get("table_title") or "").strip()
    if cap:
        return cap
    raw_tj = item.get("table_json")
    try:
        if isinstance(raw_tj, str) and raw_tj.strip():
            parsed = json.loads(raw_tj)
        elif isinstance(raw_tj, dict):
            parsed = raw_tj
        else:
            parsed = None
        if isinstance(parsed, dict):
            cap = str(parsed.get("caption") or parsed.get("table_title") or "").strip()
            if cap:
                return cap
    except Exception:
        pass
    text = str(item.get("text") or "")
    m = _TABLE_CAPTION_RE.search(text)
    if m:
        return m.group(1).strip()
    return ""


def _table_payload_from_chunk(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    table = item.get("table")
    if isinstance(table, dict) and (table.get("headers") or table.get("rows")):
        return table
    raw = item.get("table_json")
    try:
        if isinstance(raw, str) and raw.strip():
            parsed = json.loads(raw)
        elif isinstance(raw, dict):
            parsed = raw
        else:
            parsed = None
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        return None
    return None


def _caption_number_coverage(caption: str, query: str) -> int:
    """How many query numbers fall in numeric bands stated in the caption.

    Domain-agnostic geometry (e.g. ``6 to <12`` covers ``8``) so sibling
    matrices whose titles encode applicability bands outrank ones that do not.
    """
    if not (caption or "").strip() or not (query or "").strip():
        return 0
    try:
        from app.rag.table_rag.independent_rows import (
            _query_numbers,
            _text_covers_number,
        )
    except Exception:
        return 0
    covered = 0
    for n in _query_numbers(query):
        if _text_covers_number(caption, n):
            covered += 1
    return covered


def _axis_label_for_affinity(text: str) -> str:
    """Axis label for word affinity: drop numerals and parenthetical units."""
    cleaned = re.sub(r"\([^)]*\)", " ", text or "")
    cleaned = re.sub(r"\d+(?:\.\d+)?", " ", cleaned)
    return cleaned.strip()


def _lookup_query_for_hydrate(query: str, chunks: Sequence[Dict[str, Any]]) -> str:
    """Mask query numbers not anchored to retrieved table axes.

    Hydrate/prune uses the query string for band matching. Numbers that only
    appear as ages, prescribed amounts, or cadence counts (no local-word
    affinity to a retrieved axis that also covers the number) are replaced
    with ``N`` so they cannot pull the wrong row/column — without changing
    hydrate or independent_rows.

    Also normalizes thousands separators and preserves numbers that form the
    same (prev_word, value) bigram as a retrieved caption (structural ids).
    """
    if not (query or "").strip() or not chunks:
        return query
    # ``1,200`` → ``1200`` so prune sees one number, not ``1`` + ``200``.
    query = _normalize_thousands_in_text(query)
    try:
        from app.rag.table_rag.independent_rows import (
            _axis_affinity,
            _parallel_value_columns,
            _query_numbers,
            _text_covers_number,
        )
    except Exception:
        return query

    # Build (cover_text, affinity_axis) pairs from retrieved table geometry.
    axes: List[Tuple[str, str]] = []
    protected_bigrams: Set[Tuple[str, float]] = set()
    for chunk in chunks:
        cap = _recover_chunk_caption(chunk)
        table = _table_payload_from_chunk(chunk)
        if not cap and table:
            cap = str(table.get("caption") or table.get("table_title") or "")
        protected_bigrams |= _caption_number_bigrams(cap)
        if not table:
            continue
        headers = [str(h or "").strip() for h in (table.get("headers") or [])]
        rows = table.get("rows") or []
        if not headers:
            continue
        value_cols = _parallel_value_columns(headers)
        key_cols = [i for i in range(len(headers)) if i not in value_cols] or [0]
        for ci in key_cols:
            label = _axis_label_for_affinity(headers[ci])
            for row in rows:
                cell = str(row[ci] if ci < len(row) else "")
                if cell:
                    axes.append((cell, label or headers[ci]))
        for ci in sorted(value_cols):
            h = headers[ci]
            axes.append((h, _axis_label_for_affinity(h) or h))

    if not axes:
        return query

    keep: Set[float] = set()
    for n in _query_numbers(query):
        for cover_text, axis_label in axes:
            if not _text_covers_number(cover_text, n):
                continue
            if _axis_affinity(n, query, axis_label) > 0:
                keep.add(n)
                break

    if not keep:
        return query

    # Rewrite via number spans (keeps thousands intact; no digit-regex split).
    parts: List[str] = []
    last = 0
    for val, start, end, written in _number_spans(query):
        parts.append(query[last:start])
        prev = _prev_word(query, start)
        if val in keep or (prev, val) in protected_bigrams:
            parts.append(written)
        else:
            parts.append("N")
        last = end
    parts.append(query[last:])
    return "".join(parts)


def _caption_coalesce_key(caption: str) -> str:
    """Stable key for grouping prose/table hits that share a caption."""
    return " ".join((caption or "").lower().split())


def _is_structured_table_chunk(item: Dict[str, Any]) -> bool:
    """True when the chunk carries a real table payload / table_id."""
    chunk_type = str(
        item.get("chunk_type") or item.get("content_type") or ""
    ).lower()
    index_kind = str(item.get("index_kind") or "").lower()
    table_kinds = {
        "table",
        "table_card",
        "table_row_window",
        "table_summary",
        "table_interpretation",
        "table_row",
    }
    return bool(
        chunk_type in table_kinds
        or index_kind in table_kinds
        or item.get("table_id")
        or item.get("table_json")
    )


def _coalesce_caption_sibling_scores(
    candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Raise structured table scores to match stronger prose caption siblings.

    Hybrid often ranks a text chunk that quotes ``Table N. …`` above the
    layout table row (no ``table_id`` on the prose hit). Table boost then
    amplifies the weaker sibling table and the wrong matrix wins. Before
    boost, copy the best caption-group score onto every structured hit that
    shares that recovered caption — no reindex required.
    """
    if not candidates:
        return candidates
    groups: Dict[str, List[int]] = {}
    caps: List[str] = []
    for idx, chunk in enumerate(candidates):
        cap = _recover_chunk_caption(chunk)
        caps.append(cap)
        if not cap:
            continue
        key = _caption_coalesce_key(cap)
        if key:
            groups.setdefault(key, []).append(idx)
    if not groups:
        return candidates

    out = [dict(c) for c in candidates]
    for key, idxs in groups.items():
        if len(idxs) < 2:
            continue
        best = max(float(out[i].get("score") or 0) for i in idxs)
        structured = [i for i in idxs if _is_structured_table_chunk(out[i])]
        if not structured:
            continue
        for i in structured:
            cur = float(out[i].get("score") or 0)
            if cur < best:
                out[i]["score"] = best
                out[i]["_caption_score_coalesced"] = True
            if caps[i] and not out[i].get("caption"):
                out[i]["caption"] = caps[i]
    return out


def _boost_table_candidates(
    query: str,
    candidates: List[Dict[str, Any]],
    *,
    modality: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Prefer table chunks when routing or numeric evidence says so.

    Uses query modality from the router and/or presence of multiple numbers —
    no keyword vocabulary for 'table/schedule/lookup'.
    """
    if not candidates:
        return candidates

    modality_l = (modality or "").lower()
    numeric_lookup = len(_query_number_strings(query or "")) >= 2
    # table/both → boost; paragraph stays text-RAG unless the question carries
    # multiple numbers (matrix-style ask without cue words).
    if modality_l == "paragraph" and not numeric_lookup:
        return candidates
    if modality_l not in {"table", "both"} and not numeric_lookup:
        return candidates

    # Prose hits that quote the same caption can outrank the layout table row;
    # fold their RRF onto the structured sibling before applying factors.
    candidates = _coalesce_caption_sibling_scores(candidates)

    q_tokens = _query_content_tokens(query or "")
    boosted: List[Dict[str, Any]] = []
    for chunk in candidates:
        item = dict(chunk)
        text = str(item.get("text") or "")
        text_l = text.lower()
        chunk_type = str(
            item.get("chunk_type") or item.get("content_type") or ""
        ).lower()
        index_kind = str(item.get("index_kind") or "").lower()
        score = float(item.get("score") or 0)
        factor = 1.0
        is_table = (
            chunk_type
            in (
                "table",
                "table_card",
                "table_row_window",
                "table_summary",
                "table_interpretation",
                "table_row",
            )
            or index_kind
            in (
                "table_card",
                "table_row_window",
                "table_summary",
                "table_interpretation",
                "table_row",
            )
            or "table facts:" in text_l
            or "table card" in text_l
            or "table interpretation" in text_l
            or bool(item.get("table_json"))
        )
        is_paragraph = not is_table and chunk_type in ("text", "paragraph", "list", "")

        if is_table:
            factor += 0.35
            # Layout ``table`` is the sole indexed unit (cards/windows dropped).
            if chunk_type == "table" or item.get("table_json"):
                factor += 0.22 if modality_l == "table" else 0.12
            elif chunk_type in ("table_row_window", "table_row") or index_kind in (
                "table_row_window",
                "table_row",
            ):
                # Legacy corpora may still hold windows until reindex.
                factor += 0.1
            elif chunk_type in ("table_card", "table_summary") or index_kind in (
                "table_card",
                "table_summary",
            ):
                factor += 0.1
        if is_table and q_tokens:
            overlap = len(q_tokens & _query_content_tokens(text))
            # Prefer the table's own caption for title overlap. Sticky section/
            # subsection headings often belong to a sibling block and must not
            # outrank the caption when one is available (works on old indexes
            # via caption recovery from table_json / chunk text).
            caption = _recover_chunk_caption(item)
            if caption:
                item["caption"] = caption
                captionish = caption
            else:
                captionish = " ".join(
                    str(item.get(k) or "")
                    for k in ("section", "subsection", "table_title")
                )
            cap_overlap = len(q_tokens & _query_content_tokens(captionish))
            if cap_overlap >= 2:
                factor += 0.35
            elif cap_overlap == 1:
                factor += 0.18
            # Caption band coverage (e.g. age/period ranges in the title).
            cap_cov = _caption_number_coverage(captionish, query or "")
            if cap_cov >= 2:
                factor += 0.45
            elif cap_cov == 1:
                factor += 0.32
            if overlap >= 2:
                factor += 0.2
            elif overlap == 1:
                factor += 0.1
            # Scope lock: "Table 1" in the question strongly prefers that caption.
            q_refs = {
                m.group(1).upper()
                for m in re.finditer(
                    r"(?i)\b(?:tables?|tbl\.?)\s*([0-9]{1,3}|[A-Z])\b",
                    query or "",
                )
            }
            if q_refs:
                c_refs = {
                    m.group(1).upper()
                    for m in re.finditer(
                        r"(?i)\b(?:tables?|tbl\.?)\s*([0-9]{1,3}|[A-Z])\b",
                        captionish + " " + text[:240],
                    )
                }
                if q_refs & c_refs:
                    factor += 0.55
                elif c_refs:
                    factor *= 0.75
        if modality_l == "table" and is_paragraph:
            factor *= 0.85
        # Stash caption coverage for a relative pass among sibling tables.
        item["_cap_num_cov"] = (
            _caption_number_coverage(
                str(item.get("caption") or ""), query or ""
            )
            if is_table
            else 0
        )
        if factor != 1.0:
            item["score"] = score * factor
            item["boost_reason"] = "structured_table"
            if modality_l:
                item["query_modality"] = modality_l
        boosted.append(item)

    # Among tables, prefer captions that cover more query numbers (e.g. an
    # age/period band in the title). Down-rank siblings with strictly lower
    # coverage so a weak vector hit with a matching band can outrank a strong
    # hit whose caption excludes that number.
    max_cov = 0
    for item in boosted:
        if item.get("boost_reason") == "structured_table":
            max_cov = max(max_cov, int(item.get("_cap_num_cov") or 0))
    if max_cov > 0:
        for item in boosted:
            cov = int(item.get("_cap_num_cov") or 0)
            if item.get("boost_reason") == "structured_table" and cov < max_cov:
                item["score"] = float(item.get("score") or 0) * 0.7
                item["boost_reason"] = "structured_table_cap_cov"
            item.pop("_cap_num_cov", None)
    else:
        for item in boosted:
            item.pop("_cap_num_cov", None)

    # Relative caption↔query overlap among siblings, ignoring tokens that
    # appear in every sibling caption (shared boilerplate). Down-rank only
    # when strictly below the sibling max so RRF order holds on ties.
    table_caps: List[Tuple[Dict[str, Any], Set[str]]] = []
    for item in boosted:
        if not item.get("boost_reason"):
            continue
        cap = str(item.get("caption") or "")
        if not cap:
            continue
        table_caps.append((item, _query_content_tokens(cap)))
    if len(table_caps) >= 2 and q_tokens:
        df: Dict[str, int] = {}
        for _item, toks in table_caps:
            for t in toks:
                df[t] = df.get(t, 0) + 1
        n_caps = len(table_caps)
        universal = {t for t, c in df.items() if c >= n_caps}
        scored_ov: List[Tuple[Dict[str, Any], int]] = []
        max_ov = 0
        for item, toks in table_caps:
            # Prefer longer tokens so tiny fragments (e.g. unit stems) do not
            # dominate sibling separation.
            ov = len(
                {
                    t
                    for t in (q_tokens & toks) - universal
                    if len(t) >= 5
                }
            )
            scored_ov.append((item, ov))
            max_ov = max(max_ov, ov)
        if max_ov > 0:
            for item, ov in scored_ov:
                if ov < max_ov:
                    item["score"] = float(item.get("score") or 0) * 0.78
                    if str(item.get("boost_reason") or "").startswith(
                        "structured_table"
                    ):
                        item["boost_reason"] = "structured_table_cap_ov"
    return boosted


def _expand_adjacent_chunks(
    selected: List[Dict[str, Any]],
    *,
    user_id: str,
    window: int,
    final_cap: int,
) -> List[Dict[str, Any]]:
    """Include neighboring chunk_index hits for tables / Table-N references.

    Uses already-retrieved candidate metadata when present; otherwise fetches
    adjacent ids from the vector store by reconstructed chunk id.
    """
    if not selected or window <= 0:
        return selected

    from app.rag.vectordb.vectorstore import get_chunks_by_ids

    existing_ids = {str(c.get("id")) for c in selected if c.get("id")}
    to_fetch: List[str] = []
    for chunk in selected:
        if not _needs_adjacent_expansion(chunk):
            continue
        doc_id = chunk.get("document_id")
        idx = chunk.get("chunk_index")
        if idx is None:
            idx = _chunk_index_from_id(chunk.get("id"))
        if doc_id is None or idx is None:
            continue
        try:
            idx_i = int(idx)
        except (TypeError, ValueError):
            continue
        for offset in range(-window, window + 1):
            if offset == 0:
                continue
            neighbor_id = f"{doc_id}_{idx_i + offset}"
            if neighbor_id not in existing_ids:
                to_fetch.append(neighbor_id)
                existing_ids.add(neighbor_id)

    if not to_fetch:
        return selected

    try:
        neighbors = get_chunks_by_ids(user_id=user_id, chunk_ids=to_fetch)
    except Exception as exc:
        logger.debug("Adjacent chunk expansion skipped: %s", exc)
        return selected

    # Keep original ranking; append neighbors until cap.
    out = list(selected)
    seen = {str(c.get("id")) for c in out if c.get("id")}
    for neighbor in neighbors:
        nid = str(neighbor.get("id") or "")
        if not nid or nid in seen:
            continue
        # Slightly down-rank neighbors so primary hits stay first.
        neighbor = dict(neighbor)
        neighbor["score"] = float(neighbor.get("score") or 0) * 0.85
        neighbor.setdefault("confidence", 0)
        out.append(neighbor)
        seen.add(nid)
        if len(out) >= max(final_cap, len(selected)):
            break
    return out[: max(final_cap, len(selected))]


# ── Main retrieval pipeline ───────────────────────────────────────────────────

@trace_function(
    "retrieve",
    metadata_factory=lambda query, user_id, document_id=None, document_ids=None, top_k=None, **_kwargs: {
        "user_id": user_id,
        "document_id": document_id,
        "embedding_model": settings.EMBEDDING_MODEL,
        "reranker_model": settings.RERANKER_MODEL,
        "top_k_retrieval": settings.TOP_K_RETRIEVAL,
        "top_k_rerank": settings.TOP_K_RERANK,
        "hybrid_search": settings.USE_HYBRID_SEARCH,
        "rrf_k": settings.RRF_K,
        "hyde_enabled": getattr(settings, "HYDE_ENABLED", False),
    },
)
def retrieve(
    query: str,
    user_id: str,
    document_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
    top_k: Optional[int] = None,
    filters: Optional[Any] = None,
    authorized_document_ids: Optional[List[str]] = None,
    infer_filters: bool = True,
) -> List[Dict[str, Any]]:
    """Full ask-time retrieval for one question.

    Optional ``filters`` (dict or MetadataFilter) adds chunk-level eligibility
    (page, section, chunk_type, table_id, …) on top of document scope.
    ``authorized_document_ids`` is the mandatory security intersection.
    Query-aware inference runs when ``infer_filters`` is True and does not
    override explicit fields.
    """
    from app.rag.retrieval.metadata_filters import (
        MetadataFilter,
        resolve_filters,
        to_legacy_document_args,
    )

    resolved = resolve_filters(
        document_id=document_id,
        document_ids=document_ids,
        explicit=filters,
        query=query,
        authorized_document_ids=authorized_document_ids,
        infer=infer_filters,
    )
    if resolved.notes:
        logger.info(
            "Metadata filters source=%s notes=%s docs=%s page=%s section=%s "
            "chunk_types=%s table_id=%s",
            resolved.source,
            resolved.notes,
            resolved.document_ids,
            resolved.page,
            resolved.section,
            resolved.chunk_types,
            resolved.table_id,
        )

    legacy = to_legacy_document_args(resolved)
    document_id = legacy["document_id"]
    document_ids = legacy["document_ids"]
    # Empty authorized intersection → no retrieval.
    if resolved.document_ids is not None and len(resolved.document_ids) == 0:
        logger.info("Metadata filter document intersection empty — returning []")
        return []

    # Multi-attach: fair-merge for modest N; large N uses one filtered hybrid pass.
    unique_ids: List[str] = []
    if document_ids and not document_id:
        seen = set()
        for raw_id in document_ids:
            doc_id = str(raw_id) if raw_id is not None else ""
            if doc_id and doc_id not in seen:
                seen.add(doc_id)
                unique_ids.append(doc_id)

    fair_merge_max = int(
        getattr(settings, "MULTI_ATTACH_FAIR_MERGE_MAX_DOCS", 20) or 20
    )
    if len(unique_ids) > 1 and len(unique_ids) <= fair_merge_max:
        final_cap = settings.TOP_K_RERANK
        # Floor at 3 so long docs still contribute more than a single snippet.
        per_doc_k = max(3, (final_cap + len(unique_ids) - 1) // len(unique_ids))
        pooled: List[Dict[str, Any]] = []
        # Drop document scope from the child filter; each call sets document_id.
        child_filter = resolved.clone(document_ids=None) if isinstance(resolved, MetadataFilter) else resolved
        for doc_id in unique_ids:
            pooled.extend(
                retrieve(
                    query=query,
                    user_id=user_id,
                    document_id=doc_id,
                    document_ids=None,
                    top_k=per_doc_k,
                    filters=child_filter,
                    authorized_document_ids=None,
                    infer_filters=False,
                )
            )

        if not pooled:
            return []

        # Fair merge: keep best chunk per doc first, then fill by score.
        by_doc: Dict[str, List[Dict[str, Any]]] = {}
        for chunk in pooled:
            key = str(chunk.get("document_id") or "")
            by_doc.setdefault(key, []).append(chunk)
        for doc_chunks in by_doc.values():
            doc_chunks.sort(
                key=lambda x: x.get("rerank_score", x.get("score", 0)),
                reverse=True,
            )

        selected: List[Dict[str, Any]] = []
        seen_ids = set()
        for doc_id in unique_ids:
            for chunk in by_doc.get(doc_id, []):
                cid = chunk.get("id")
                if cid in seen_ids:
                    continue
                selected.append(chunk)
                seen_ids.add(cid)
                break

        remainder = [
            c
            for doc_chunks in by_doc.values()
            for c in doc_chunks
            if c.get("id") not in seen_ids
        ]
        remainder.sort(
            key=lambda x: x.get("rerank_score", x.get("score", 0)),
            reverse=True,
        )
        for chunk in remainder:
            if len(selected) >= final_cap:
                break
            cid = chunk.get("id")
            if cid in seen_ids:
                continue
            selected.append(chunk)
            seen_ids.add(cid)

        selected = _diversify_cross_doc(
            selected,
            final_k=final_cap,
            max_per_document=int(
                getattr(settings, "RAG_MAX_CHUNKS_PER_DOCUMENT", 3) or 3
            ),
            dedupe_chars=int(
                getattr(settings, "RAG_CROSS_DOC_DEDUP_CHARS", 160) or 160
            ),
            enabled=bool(
                getattr(settings, "RAG_CROSS_DOC_DEDUP_ENABLED", True)
            ),
        )

        if selected:
            max_score = max(
                chunk.get("rerank_score", chunk.get("score", 0)) for chunk in selected
            )
            max_score = max(max_score, 0.001)
            for chunk in selected:
                raw = chunk.get("rerank_score", chunk.get("score", 0))
                chunk["confidence"] = round((raw / max_score) * 100, 1)
                if "rerank_score" in chunk:
                    chunk["score"] = round(chunk["rerank_score"], 4)
                    del chunk["rerank_score"]

        selected = _exclude_soft_deleted_chunks(selected, user_id)
        from app.security.document_security import exclude_blocked_security_chunks

        selected = exclude_blocked_security_chunks(selected, user_id)

        from app.observability import chunks_retrieved_var

        chunks_retrieved_var.set(len(selected))
        logger.info(
            "Retrieved %d chunks across %d attached docs for query: '%s'",
            len(selected),
            len(unique_ids),
            query,
        )
        return selected

    if len(unique_ids) > fair_merge_max:
        # Hundreds of attached docs: per-doc retrieve collapses to k≈2 and is
        # O(N) expensive. One hybrid pass with Chroma $in / multi-pickle BM25.
        logger.info(
            "Multi-attach N=%d > %d — using single filtered hybrid pass",
            len(unique_ids),
            fair_merge_max,
        )
        document_id = None
        document_ids = unique_ids

    # Stage 1 always gathers a wide candidate pool. ``top_k`` only controls the
    # final slice after boost/rerank (agent typically passes TOP_K_RERANK=8).
    stage1_top_k = max(int(settings.TOP_K_RETRIEVAL or 40), int(top_k or 0))
    timings: Dict[str, Any] = {
        "scope": (
            "single_doc"
            if document_id and not document_ids
            else ("multi_doc" if document_ids else "whole_corpus")
        ),
        "document_id": document_id,
        "document_ids_count": len(document_ids or []) if document_ids else 0,
        "stages_ms": {},
    }
    retrieve_t0 = time.perf_counter()
    parallel_hybrid = bool(getattr(settings, "RETRIEVAL_PARALLEL_HYBRID", True))

    def _run_chroma(query_embedding: List[float]) -> List[Dict[str, Any]]:
        try:
            # Touch numpy on this thread before chromadb/hnsw so a cold import
            # cannot race with the sibling BM25 worker thread.
            import numpy  # noqa: F401

            return query_chunks(
                query_embedding=query_embedding,
                user_id=user_id,
                document_id=document_id,
                document_ids=document_ids,
                top_k=stage1_top_k,
                filters=resolved,
            )
        except Exception as exc:
            logger.warning(
                "Vector retrieval failed, continuing without dense hits: %s",
                exc,
            )
            return []

    def _run_bm25(search_query: str) -> List[Dict[str, Any]]:
        try:
            from app.rag.retrieval.bm25 import query_bm25

            return query_bm25(
                query=search_query,
                user_id=user_id,
                document_id=document_id,
                document_ids=document_ids,
                top_k=stage1_top_k,
                filters=resolved,
            )
        except Exception as exc:
            logger.warning("BM25 retrieval failed, using vector-only: %s", exc)
            return []

    def _hybrid_pair(
        query_embedding: List[float],
        bm25_query: str,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, float]]:
        """Run Chroma + BM25 (optionally overlapped) and return both lists."""
        stage_ms: Dict[str, float] = {}
        if settings.USE_HYBRID_SEARCH and parallel_hybrid:
            t_pair = time.perf_counter()
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_v = pool.submit(_run_chroma, query_embedding)
                fut_b = pool.submit(_run_bm25, bm25_query)
                vector_results = fut_v.result()
                bm25_results = fut_b.result()
            stage_ms["chroma_bm25_parallel_ms"] = _ms_since(t_pair)
            return vector_results, bm25_results, stage_ms

        t_v = time.perf_counter()
        vector_results = _run_chroma(query_embedding)
        stage_ms["chroma_ms"] = _ms_since(t_v)
        bm25_results: List[Dict[str, Any]] = []
        if settings.USE_HYBRID_SEARCH:
            t_b = time.perf_counter()
            bm25_results = _run_bm25(bm25_query)
            stage_ms["bm25_ms"] = _ms_since(t_b)
        return vector_results, bm25_results, stage_ms

    def _stage1_for_queries(search_queries: List[str]) -> List[Dict[str, Any]]:
        from app.rag.retrieval.hyde import dense_embedding_for_query, hyde_enabled

        # ── HyDE path: one dense vector from hypo doc; BM25 on original query ─
        if hyde_enabled():
            try:
                query_vector, hypo_text = dense_embedding_for_query(query)
                if hypo_text:
                    try:
                        from app.rag.retrieval.rag_debug import record_rewrites

                        # Telemetry only — hypo never enters answer context.
                        record_rewrites([f"[hyde] {hypo_text[:500]}"])
                    except Exception:
                        pass
            except Exception as exc:
                logger.warning(
                    "HyDE/vector retrieval failed, continuing without dense hits: %s",
                    exc,
                )
                query_vector = embed_query(query)

            vector_results, bm25_results, pair_ms = _hybrid_pair(
                query_vector, query
            )
            for k, v in pair_ms.items():
                timings["stages_ms"][k] = (
                    float(timings["stages_ms"].get(k, 0.0)) + float(v)
                )

            if not vector_results and not bm25_results:
                return []
            if settings.USE_HYBRID_SEARCH:
                merged = rrf_merge(
                    vector_results=vector_results,
                    bm25_results=bm25_results,
                    k=settings.RRF_K,
                )
                for chunk in merged:
                    chunk["score"] = chunk.pop("rrf_score")
                return merged
            return vector_results

        # ── Default path: multi-query dense + BM25 per variant ───────────────
        # Numeric clinical asks expand to ≤4 variants; run them overlapped so
        # wall time ≈ slowest variant (not sum). Each variant still overlaps
        # Chroma+BM25 via `_hybrid_pair`.
        def _one_variant(search_query: str) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
            stage_ms: Dict[str, float] = {}
            t_embed = time.perf_counter()
            query_vector = embed_query(search_query)
            stage_ms["embed_ms"] = _ms_since(t_embed)

            vector_results, bm25_results, pair_ms = _hybrid_pair(
                query_vector, search_query
            )
            stage_ms.update(pair_ms)

            if settings.USE_HYBRID_SEARCH:
                if not vector_results and not bm25_results:
                    return [], stage_ms
                merged = rrf_merge(
                    vector_results=vector_results,
                    bm25_results=bm25_results,
                    k=settings.RRF_K,
                )
                for chunk in merged:
                    chunk["score"] = chunk.pop("rrf_score")
                return merged, stage_ms
            return list(vector_results), stage_ms

        pool: List[Dict[str, Any]] = []
        if len(search_queries) <= 1:
            results = [_one_variant(search_queries[0])] if search_queries else []
        else:
            workers = min(len(search_queries), 4)
            with ThreadPoolExecutor(max_workers=workers) as variant_pool:
                results = list(variant_pool.map(_one_variant, search_queries))

        for merged, stage_ms in results:
            for k, v in stage_ms.items():
                timings["stages_ms"][k] = (
                    float(timings["stages_ms"].get(k, 0.0)) + float(v)
                )
            pool.extend(merged)
        return pool

    # ── Stage 1: Hybrid retrieval (LLM rewrite OFF by default) ───────────────
    search_queries = transform_query(query, allow_llm_rewrite=False)

    query_modality = "both"
    try:
        from app.rag.table_rag.routing import route_query

        route = route_query(query)
        query_modality = route.modality.value
        logger.info(
            "TableRAG route=%s reason=%s structured=%s for query='%s'",
            route.modality.value,
            route.reason,
            route.wants_structured_lookup,
            query[:120],
        )
    except Exception as exc:
        logger.debug("TableRAG routing unavailable: %s", exc)

    try:
        from app.rag.retrieval.rag_debug import record_rewrites

        record_rewrites(search_queries)
    except Exception:
        pass

    t_stage1 = time.perf_counter()
    all_candidates = _stage1_for_queries(search_queries)
    timings["stages_ms"]["stage1_total_ms"] = _ms_since(t_stage1)
    if not all_candidates:
        timings["total_ms"] = _ms_since(retrieve_t0)
        _retrieve_timings.set(timings)
        return []

    candidates = _merge_candidates(all_candidates)

    # Low-confidence fallback: HyDE dense pass and/or LLM rewrite when top-1 RRF
    # is weak. RRF with k=60 ≈ 0.0125–0.033; single-list rank-1 ≈ 0.0164.
    rewrite_threshold = float(
        getattr(settings, "TABLE_RAG_REWRITE_FALLBACK_THRESHOLD", 0.014) or 0.014
    )
    top1 = max((float(c.get("score") or 0) for c in candidates), default=0.0)
    rewrite_triggered = False
    hyde_fallback_triggered = False
    if top1 < rewrite_threshold:
        # Prefer HyDE for vocab mismatch before (or instead of) paraphrase rewrite.
        skip_hyde_scoped = bool(
            getattr(settings, "HYDE_SKIP_WHEN_SCOPED", True)
        ) and bool(document_id) and not document_ids
        if (
            bool(getattr(settings, "HYDE_ON_LOW_CONFIDENCE", True))
            and not bool(getattr(settings, "HYDE_ENABLED", False))
            and not skip_hyde_scoped
        ):
            try:
                from app.rag.retrieval.hyde import dense_embedding_for_query

                query_vector, hypo_text = dense_embedding_for_query(
                    query, force=True
                )
                if hypo_text:
                    hyde_fallback_triggered = True
                    try:
                        from app.rag.retrieval.rag_debug import record_rewrites

                        record_rewrites([f"[hyde_fallback] {hypo_text[:500]}"])
                    except Exception:
                        pass
                vector_results = query_chunks(
                    query_embedding=query_vector,
                    user_id=user_id,
                    document_id=document_id,
                    document_ids=document_ids,
                    top_k=stage1_top_k,
                    filters=resolved,
                )
                if vector_results:
                    # Merge HyDE dense hits with existing RRF pool via a synthetic
                    # BM25-empty RRF so ranks stay comparable.
                    fused = rrf_merge(
                        vector_results=vector_results,
                        bm25_results=[],
                        k=settings.RRF_K,
                    )
                    for chunk in fused:
                        chunk["score"] = chunk.pop("rrf_score")
                    candidates = _merge_candidates(candidates + fused)
                    top1 = max(
                        (float(c.get("score") or 0) for c in candidates),
                        default=top1,
                    )
            except Exception as exc:
                logger.warning("HyDE low-confidence fallback skipped: %s", exc)

        if top1 < rewrite_threshold and not getattr(
            settings, "TABLE_RAG_QUERY_REWRITE_ENABLED", False
        ):
            try:
                expanded = transform_query(query, allow_llm_rewrite=True)
                new_queries = [q for q in expanded if q not in search_queries]
                if new_queries:
                    rewrite_triggered = True
                    extra = _stage1_for_queries(new_queries)
                    if extra:
                        candidates = _merge_candidates(candidates + extra)
                        search_queries = _dedupe_queries(
                            [*search_queries, *new_queries]
                        )
                        try:
                            from app.rag.retrieval.rag_debug import record_rewrites

                            record_rewrites(search_queries)
                        except Exception:
                            pass
            except Exception as exc:
                logger.warning("Rewrite fallback skipped: %s", exc)

    logger.info(
        "TableRAG rewrite_gate top1_rrf_score=%.6f threshold=%.6f "
        "rewrite_triggered=%s hyde_fallback=%s",
        top1,
        rewrite_threshold,
        rewrite_triggered,
        hyde_fallback_triggered,
    )
    try:
        from app.rag.table_rag.telemetry import record_rewrite_gate

        record_rewrite_gate(
            top1_rrf_score=top1, rewrite_triggered=rewrite_triggered
        )
    except Exception:
        pass
    # Stash on chunks for calibrators / eval scripts.
    for chunk in candidates:
        chunk.setdefault("_top1_rrf_score", top1)
        chunk.setdefault("_rewrite_triggered", rewrite_triggered)
        chunk.setdefault("_hyde_fallback_triggered", hyde_fallback_triggered)

    t_boost = time.perf_counter()
    candidates = _boost_table_candidates(
        query, candidates, modality=query_modality
    )
    # Collapse card/window hits per table_id before cross-encoder + hydrate.
    candidates = _dedupe_table_hits_by_table_id(candidates)
    timings["stages_ms"]["table_boost_dedupe_ms"] = _ms_since(t_boost)

    # Soft-delete BEFORE Bedrock so trash docs never consume rerank $ / latency.
    t_soft = time.perf_counter()
    candidates = _exclude_soft_deleted_chunks(candidates, user_id)
    from app.security.document_security import exclude_blocked_security_chunks

    candidates = exclude_blocked_security_chunks(candidates, user_id)
    timings["stages_ms"]["soft_delete_filter_ms"] = _ms_since(t_soft)

    # ── Stage 2: Cross-encoder reranking ─────────────────────────────────────
    final_k = top_k if top_k is not None else settings.TOP_K_RERANK
    # Table-heavy routes: fewer final chunks to control LLM input tokens.
    # (Previously widened by +2 which ballooned hydrated table appendices.)
    if query_modality == "table":
        table_k = int(getattr(settings, "TABLE_RAG_ANSWER_TOP_K", 5) or 5)
        final_k = min(final_k, max(3, table_k))
    reranker = get_reranker()

    # Bound Bedrock payload by RRF score. Adaptive mode may shrink for
    # strong/scoped hits but never below RERANK_ADAPTIVE_MIN (default 40).
    rerank_cap = int(getattr(settings, "RERANK_MAX_CANDIDATES", 80) or 80)
    adaptive_min = int(getattr(settings, "RERANK_ADAPTIVE_MIN", 40) or 40)
    if bool(getattr(settings, "RERANK_ADAPTIVE_CANDIDATES", True)):
        adaptive_scoped = int(getattr(settings, "RERANK_ADAPTIVE_SCOPED", 60) or 60)
        scoped = bool(document_id) and not document_ids
        strong = float(top1 or 0.0) >= 0.02
        if scoped and strong:
            rerank_cap = min(rerank_cap, adaptive_min)
        elif scoped or strong:
            rerank_cap = min(rerank_cap, adaptive_scoped)
    floor = max(final_k * 2, adaptive_min, final_k)
    effective_cap = max(rerank_cap, floor) if rerank_cap > 0 else floor
    # Re-apply adaptive ceiling so floor cannot re-inflate past the chosen cap.
    if bool(getattr(settings, "RERANK_ADAPTIVE_CANDIDATES", True)) and rerank_cap > 0:
        effective_cap = max(min(effective_cap, rerank_cap), floor)
    timings["rerank_candidate_cap"] = effective_cap
    if effective_cap > 0 and len(candidates) > effective_cap:
        candidates = sorted(
            candidates,
            key=lambda x: float(x.get("score") or 0),
            reverse=True,
        )[:effective_cap]

    # Stage-1 order (pre–Bedrock rerank) for NDCG@10 against rerank scores.
    stage1_ranked_ids = [
        str(chunk.get("id"))
        for chunk in sorted(
            candidates,
            key=lambda x: float(x.get("score") or 0),
            reverse=True,
        )
        if chunk.get("id") is not None
    ]

    rerank_enabled = reranker is not None
    ndcg_at_10 = None
    rerank_latency_ms: Optional[float] = None
    rerank_error: Optional[str] = None
    # Ask reranker for a slightly wider pool, then diversify down to final_k so
    # cross-doc near-duplicates do not monopolize the context window.
    diversify_enabled = bool(
        getattr(settings, "RAG_CROSS_DOC_DEDUP_ENABLED", True)
    )
    rerank_pool_k = final_k
    if diversify_enabled:
        rerank_pool_k = min(
            len(candidates),
            max(final_k * 2, final_k + 4),
        )

    if reranker is not None:
        _t_rerank = time.perf_counter()
        try:
            top_chunks = reranker.rerank(
                query=query,
                documents=candidates,
                top_k=rerank_pool_k,
                user_id=user_id,
            )
        except Exception as exc:
            rerank_error = str(exc)[:500]
            logger.warning("Reranker failed, falling back to score sort: %s", exc)
            candidates.sort(key=lambda x: x.get("score", 0), reverse=True)
            top_chunks = candidates[:rerank_pool_k]
            rerank_enabled = False
        finally:
            rerank_latency_ms = round((time.perf_counter() - _t_rerank) * 1000, 2)
        try:
            from app.rag.retrieval.ranking_metrics import ndcg_at_k

            relevance_by_id = {
                str(chunk.get("id")): float(chunk.get("rerank_score") or 0)
                for chunk in candidates
                if chunk.get("id") is not None
                and chunk.get("rerank_score") is not None
            }
            if relevance_by_id:
                ndcg_at_10 = ndcg_at_k(
                    relevance_by_id,
                    stage1_ranked_ids,
                    k=10,
                )
        except Exception as exc:
            logger.debug("NDCG@10 skipped: %s", exc)
            ndcg_at_10 = None
    else:
        candidates.sort(key=lambda x: x.get("score", 0), reverse=True)
        top_chunks = candidates[:rerank_pool_k]

    t_div = time.perf_counter()
    top_chunks = _diversify_cross_doc(
        top_chunks,
        final_k=final_k,
        max_per_document=int(
            getattr(settings, "RAG_MAX_CHUNKS_PER_DOCUMENT", 3) or 3
        ),
        dedupe_chars=int(
            getattr(settings, "RAG_CROSS_DOC_DEDUP_CHARS", 160) or 160
        ),
        enabled=diversify_enabled,
    )
    timings["stages_ms"]["diversify_ms"] = _ms_since(t_div)

    # Expand table / Table-N hits with neighboring chunks for complete grids.
    # Skip for table modality by default — adjacent prose/tables explode tokens.
    expand_adjacent = bool(getattr(settings, "RAG_EXPAND_ADJACENT_CHUNKS", True))
    if query_modality == "table" and not bool(
        getattr(settings, "RAG_EXPAND_ADJACENT_FOR_TABLES", False)
    ):
        expand_adjacent = False
    if expand_adjacent:
        t_adj = time.perf_counter()
        top_chunks = _expand_adjacent_chunks(
            top_chunks,
            user_id=user_id,
            window=int(getattr(settings, "RAG_ADJACENT_CHUNK_WINDOW", 1) or 1),
            final_cap=max(final_k + 2, final_k),
        )
        timings["stages_ms"]["adjacent_expand_ms"] = _ms_since(t_adj)

    # ── Confidence normalisation ──────────────────────────────────────────────
    if top_chunks:
        max_score = max(
            chunk.get("rerank_score", chunk.get("score", 0))
            for chunk in top_chunks
        )
        max_score = max(max_score, 0.001)

        for chunk in top_chunks:
            raw = chunk.get("rerank_score", chunk.get("score", 0))
            chunk["confidence"] = round((raw / max_score) * 100, 1)
            if "rerank_score" in chunk:
                # Keep both: score = final ranking signal; rerank_score for traces.
                chunk["score"] = round(float(chunk["rerank_score"]), 4)
                chunk["rerank_score"] = round(float(chunk["rerank_score"]), 4)
            chunk.setdefault("query_modality", query_modality)

    # Soft-delete already applied pre-rerank; re-check final set cheaply.
    t_soft2 = time.perf_counter()
    top_chunks = _exclude_soft_deleted_chunks(top_chunks, user_id)
    from app.security.document_security import exclude_blocked_security_chunks

    top_chunks = exclude_blocked_security_chunks(top_chunks, user_id)
    timings["stages_ms"]["soft_delete_filter_ms"] = float(
        timings["stages_ms"].get("soft_delete_filter_ms", 0.0)
    ) + _ms_since(t_soft2)

    # Hydrate full structured tables from SQL for answer generation.
    needs_hydrate = getattr(settings, "TABLE_RAG_HYDRATE_ON_RETRIEVE", True) and getattr(
        settings, "TABLE_RAG_ENABLED", True
    )
    if needs_hydrate and bool(
        getattr(settings, "TABLE_RAG_SKIP_HYDRATE_WITHOUT_TABLE_HITS", True)
    ):
        has_table_hit = any(
            str(c.get("table_id") or "").strip()
            or str(c.get("chunk_type") or "").lower() in {"table", "table_card", "table_row", "table_row_window"}
            or str(c.get("content_type") or "").lower() == "table"
            or c.get("table_json")
            for c in top_chunks
        )
        table_ref_in_query = bool(
            re.search(r"(?i)\b(?:tables?|tbl\.?)\s*([0-9]{1,3}|[A-Z])\b", query or "")
        )
        if query_modality != "table" and not has_table_hit and not table_ref_in_query:
            needs_hydrate = False
            timings["hydrate_skipped"] = "no_table_hits"
    if needs_hydrate:
        try:
            from app.rag.table_rag import hydrate_retrieved_tables

            # Scrub unanchored numbers (age/prescribed/cadence) before prune.
            t_hyd = time.perf_counter()
            hydrate_query = _lookup_query_for_hydrate(query, top_chunks)
            top_chunks = hydrate_retrieved_tables(
                top_chunks, user_id=user_id, query=hydrate_query
            )
            # Hydrate may re-order by caption overlap; restore retrieval scores
            # so boost/RRF ranking (e.g. indication-matched table) stays first.
            top_chunks.sort(
                key=lambda x: float(x.get("score") or 0),
                reverse=True,
            )
            timings["stages_ms"]["table_hydrate_ms"] = _ms_since(t_hyd)
        except Exception as exc:
            logger.warning("TableRAG hydrate skipped: %s", exc)

    from app.observability import chunks_retrieved_var
    chunks_retrieved_var.set(len(top_chunks))
    method = "hybrid_rrf" if settings.USE_HYBRID_SEARCH else "vector"
    if rerank_enabled:
        method = f"{method}+rerank"

    reranked_ids = [str(c.get("id")) for c in top_chunks if c.get("id")]
    top_rerank_scores = [
        round(float(c.get("rerank_score")), 4)
        for c in top_chunks
        if c.get("rerank_score") is not None
    ][:8]
    reranker_stats = {
        "enabled": bool(rerank_enabled),
        "provider": "bedrock" if reranker is not None or rerank_error else None,
        "model": (
            (
                getattr(reranker, "model_name", None)
                or getattr(settings, "RERANKER_MODEL", None)
            )
            if (reranker is not None or rerank_error)
            else None
        ),
        "region": getattr(reranker, "region", None) if reranker is not None else None,
        "latency_ms": rerank_latency_ms,
        "candidates_in": len(candidates),
        "results_out": len(top_chunks),
        "top_k": final_k,
        "ndcg_at_10": ndcg_at_10,
        "stage1_top_ids": stage1_ranked_ids[:10],
        "reranked_top_ids": reranked_ids[:10],
        "top_rerank_scores": top_rerank_scores,
        "error": rerank_error,
    }

    if rerank_latency_ms is not None:
        timings["stages_ms"]["rerank_ms"] = float(rerank_latency_ms)
    timings["stages_ms"]["total_ms"] = _ms_since(retrieve_t0)
    timings["total_ms"] = timings["stages_ms"]["total_ms"]
    timings["candidate_count"] = len(candidates)
    timings["result_count"] = len(top_chunks)
    timings["rewrite_triggered"] = rewrite_triggered
    timings["hyde_fallback_triggered"] = hyde_fallback_triggered
    timings["search_queries"] = list(search_queries)
    timings["api_calls"] = {
        "rerank": 0,
        "hyde_llm": 1 if hyde_fallback_triggered else 0,
        "rewrite_llm": 1 if rewrite_triggered else 0,
    }
    timings["estimated_cost_usd"] = {
        "rerank": None,
        "total_tracked": None,
    }
    try:
        from app.rag.retrieval.bm25 import bm25_cache_stats

        timings["bm25_cache"] = bm25_cache_stats()
    except Exception:
        pass
    try:
        from app.rag.retrieval.reranker import get_last_rerank_meta, rerank_cache_stats

        meta = get_last_rerank_meta()
        timings["rerank_meta"] = meta
        timings["rerank_cache"] = rerank_cache_stats()
        timings["api_calls"]["rerank"] = int(meta.get("api_calls") or 0)
        timings["estimated_cost_usd"]["rerank"] = meta.get("estimated_cost_usd")
        timings["estimated_cost_usd"]["total_tracked"] = meta.get(
            "estimated_cost_usd"
        )
    except Exception:
        pass
    try:
        from app.rag.table_rag.store import table_sql_cache_stats

        timings["table_sql_cache"] = table_sql_cache_stats()
    except Exception:
        pass
    _retrieve_timings.set(timings)

    try:
        from app.rag.retrieval.rag_debug import record_retrieval

        record_retrieval(
            method=method,
            chunks=top_chunks,
            rerank_enabled=rerank_enabled,
        )
    except Exception:
        pass
    try:
        from app.services import ai_tracing

        # Persist full stage timings so admin traces show parallel Chroma/BM25
        # correctly (wall clock via chroma_bm25_parallel_ms, not sum).
        stages_ms = dict(timings.get("stages_ms") or {})
        ai_tracing.record_retrieval(
            search_query=query,
            search_method=method,
            chunks=top_chunks,
            filters={
                "document_id": document_id,
                "document_ids": document_ids,
                "top_k": final_k,
                "query_modality": query_modality,
                "rewrite_triggered": rewrite_triggered,
                "top1_rrf_score": top1,
            },
            selected_chunk_ids=reranked_ids,
            duration_ms=float(timings.get("total_ms") or 0.0) or rerank_latency_ms,
            metadata={
                "search_queries": search_queries,
                "rerank_enabled": rerank_enabled,
                "candidate_count": len(candidates),
                "candidates_before_rerank": len(candidates),
                "results_after_rerank": len(top_chunks),
                "stages_ms": stages_ms,
                "bm25_cache": timings.get("bm25_cache"),
                "rerank_cache": timings.get("rerank_cache"),
                "table_sql_cache": timings.get("table_sql_cache"),
                "api_calls": timings.get("api_calls"),
                "estimated_cost_usd": timings.get("estimated_cost_usd"),
                "ndcg_at_10": ndcg_at_10,
                "ndcg_at_10_definition": (
                    "NDCG@10 (Normalized Discounted Cumulative Gain) measures "
                    "how good your RAG system is at ranking relevant documents "
                    "in its top 10 results."
                ),
                "ndcg_at_10_note": (
                    "Proxy: stage-1 (hybrid) order scored with Bedrock Cohere "
                    "Rerank 3.5 relevance. Higher is better (1.0 = ideal). "
                    "Null when reranker is off or scores are unavailable. "
                    "Not a labeled-eval metric."
                    if rerank_enabled
                    else "Enable RERANKER_ENABLED to compute NDCG@10."
                ),
                "reranker": reranker_stats,
            },
        )
    except Exception:
        pass
    logger.info(
        "Retrieved %d relevant chunks for query: '%s'",
        len(top_chunks),
        query,
    )

    return top_chunks


# =============================================================================
# PIPELINE FLOW WITH EXACT EXAMPLE
# =============================================================================
#
# A. Actual input
#    query: str = _EX_Q
#    user_id: str = _EX_USER          # ILLUSTRATIVE
#    document_id: str = _EX_DOC       # ILLUSTRATIVE Xolair id from prior UI test
#    top_k: Optional[int] = 8         # as passed by agent Ollama path
#
# B. Stage chain (default config: hybrid ON, rerank OFF)
#
#    transform_query(_EX_Q)
#      → [original, ≤3 paraphrases]   # paraphrases ILLUSTRATIVE / live LLM
#
#    for each search_query:
#      embed_query(search_query)           → List[float] dim 768
#      query_chunks(..., top_k=TOP_K_RETRIEVAL)  → semantic hits
#      query_bm25(..., top_k=TOP_K_RETRIEVAL)    → lexical hits
#      rrf_merge(..., k=60)                → rrf_score → renamed score
#
#    _merge_candidates(all_candidates)
#    _boost_table_candidates(...)
#    get_reranker() → None
#    sort by score; top_chunks = candidates[:final_k]  # final_k = top_k or 8
#    optional adjacent expand for table hits
#    confidence % relative to max score
#
# C. Before → after (compact)
#    Original question
#      → query variants (≤4 strings)
#      → query embedding (768-d)
#      → vector search results (list[dict] score=1-distance)
#      → BM25 results (list[dict] raw BM25 score)
#      → RRF merge (rrf_score / score)
#      → deduplication (_merge_candidates)
#      → structured-table boost (domain-agnostic lookup queries)
#      → reranking SKIPPED (RERANKER_ENABLED=False)
#      → final chunks ≤8 with confidence (+ adjacent expand)
#
# D. Verified vs illustrative
#    VERIFIED: TOP_K_*, RRF_K, USE_HYBRID_SEARCH, RERANKER_ENABLED=False,
#      models nomic-embed-text / qwen2.5:3b for rewrite.
#    ILLUSTRATIVE: chunk text, pages, numeric scores, rewrite strings, UUIDs.
#
# Next: agent.py formats these chunks into the LLM prompt.
# =============================================================================
