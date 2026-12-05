"""
Layered metadata filters for hybrid retrieval.

Layers (precedence high → low):
  1. security  — ownership / authorized document_ids (never overridable)
  2. explicit  — API / attachment filters
  3. inferred  — conservative query-aware heuristics (skipped when uncertain)

Dense (Chroma) gets pushable ``where`` clauses. BM25 filters the chunk pool
*before* top-k truncation so eligibility is equivalent across backends.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

logger = logging.getLogger(__name__)

# Client-supplied keys that may appear in ChatRequest.filters.
# Anything else (user_id, tenant_id, …) is rejected.
ALLOWED_EXPLICIT_KEYS = frozenset(
    {
        "document_id",
        "document_ids",
        "chunk_type",
        "page",
        "page_number",  # alias → page
        "page_start",
        "page_end",
        "section",
        "section_id",
        "parent_section_id",
        "table_id",
    }
)

_PAGE_RE = re.compile(
    r"(?:\bon\s+)?(?:page|p\.?)\s*(?P<num>\d+)\b",
    re.IGNORECASE,
)
_TABLE_INTENT_RE = re.compile(
    r"\b(?:tables?|tabular|spreadsheet)\b",
    re.IGNORECASE,
)
_SECTION_RE = re.compile(
    r"(?:in|from|under|within)\s+(?:the\s+)?"
    r"(?:(?P<quoted>[\"'“”][^\"'“”]{2,120}[\"'“”])|"
    r"(?P<named>[A-Z][\w\s\-/,&]{1,80}?))"
    r"\s+section\b",
    re.IGNORECASE,
)
_SECTION_ALT_RE = re.compile(
    r"\bsection\s+(?:titled|called|named)?\s*"
    r"(?P<quoted>[\"'“”][^\"'“”]{2,120}[\"'“”])",
    re.IGNORECASE,
)


def _uniq(ids: Optional[Iterable[Any]]) -> List[str]:
    out: List[str] = []
    seen = set()
    if not ids:
        return out
    for raw in ids:
        text = str(raw).strip() if raw is not None else ""
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _as_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _norm_str(value: Any) -> str:
    return str(value or "").strip()


@dataclass
class MetadataFilter:
    """Unified eligibility filter applied to dense + BM25 retrieval."""

    document_ids: Optional[List[str]] = None
    chunk_types: Optional[List[str]] = None
    page: Optional[int] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    section: Optional[str] = None
    section_match: str = "contains"  # "eq" | "contains"
    section_id: Optional[str] = None
    parent_section_id: Optional[str] = None
    table_id: Optional[str] = None
    # Provenance for observability / debugging
    source: str = "explicit"  # security | explicit | inferred | merged
    notes: List[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not any(
            [
                self.document_ids,
                self.chunk_types,
                self.page is not None,
                self.page_start is not None,
                self.page_end is not None,
                self.section,
                self.section_id,
                self.parent_section_id,
                self.table_id,
            ]
        )

    def has_section_contains(self) -> bool:
        return bool(self.section) and self.section_match == "contains"

    def clone(self, **kwargs: Any) -> "MetadataFilter":
        return replace(self, **kwargs)


def from_document_scope(
    document_id: Optional[str] = None,
    document_ids: Optional[Sequence[str]] = None,
    *,
    source: str = "explicit",
) -> MetadataFilter:
    """Build a filter from the legacy document_id / document_ids API."""
    ids: List[str] = []
    if document_id:
        ids = _uniq([document_id])
    elif document_ids:
        ids = _uniq(document_ids)
    return MetadataFilter(
        document_ids=ids or None,
        source=source,
        notes=["document_scope"] if ids else [],
    )


def from_mapping(raw: Optional[Mapping[str, Any]], *, source: str = "explicit") -> MetadataFilter:
    """Parse a whitelist-validated mapping into a MetadataFilter."""
    if not raw:
        return MetadataFilter(source=source)

    unknown = set(raw.keys()) - ALLOWED_EXPLICIT_KEYS
    if unknown:
        raise ValueError(
            "Unsupported filter keys: "
            + ", ".join(sorted(unknown))
            + ". Allowed: "
            + ", ".join(sorted(ALLOWED_EXPLICIT_KEYS))
        )

    doc_ids = _uniq(raw.get("document_ids") or [])
    single = raw.get("document_id")
    if single:
        doc_ids = _uniq([*doc_ids, single])

    chunk_type = raw.get("chunk_type")
    chunk_types: Optional[List[str]] = None
    if isinstance(chunk_type, list):
        chunk_types = _uniq(chunk_type)
    elif chunk_type not in (None, ""):
        chunk_types = [str(chunk_type).strip().lower()]

    page = _as_int(raw.get("page", raw.get("page_number")))
    page_start = _as_int(raw.get("page_start"))
    page_end = _as_int(raw.get("page_end"))

    section = _norm_str(raw.get("section")) or None
    section_id = _norm_str(raw.get("section_id")) or None
    parent_section_id = _norm_str(raw.get("parent_section_id")) or None
    table_id = _norm_str(raw.get("table_id")) or None

    return MetadataFilter(
        document_ids=doc_ids or None,
        chunk_types=chunk_types or None,
        page=page,
        page_start=page_start,
        page_end=page_end,
        section=section,
        section_match="eq" if section_id else ("contains" if section else "eq"),
        section_id=section_id,
        parent_section_id=parent_section_id,
        table_id=table_id,
        source=source,
    )


def merge_filters(
    *layers: Optional[MetadataFilter],
) -> MetadataFilter:
    """Merge filter layers. Earlier layers win on conflicts; document_ids intersect."""
    active = [f for f in layers if f is not None and not f.is_empty()]
    if not active:
        return MetadataFilter(source="merged")

    result = MetadataFilter(source="merged", notes=[])
    doc_sets: List[List[str]] = []

    for layer in active:
        result.notes.extend(layer.notes or [])
        if layer.document_ids:
            doc_sets.append(list(layer.document_ids))
        if layer.chunk_types and result.chunk_types is None:
            result.chunk_types = list(layer.chunk_types)
        if layer.page is not None and result.page is None:
            result.page = layer.page
        if layer.page_start is not None and result.page_start is None:
            result.page_start = layer.page_start
        if layer.page_end is not None and result.page_end is None:
            result.page_end = layer.page_end
        if layer.section and result.section is None:
            result.section = layer.section
            result.section_match = layer.section_match
        if layer.section_id and result.section_id is None:
            result.section_id = layer.section_id
        if layer.parent_section_id and result.parent_section_id is None:
            result.parent_section_id = layer.parent_section_id
        if layer.table_id and result.table_id is None:
            result.table_id = layer.table_id

    if doc_sets:
        # Intersection: security ∩ explicit ∩ inferred document scopes.
        common = set(doc_sets[0])
        for nxt in doc_sets[1:]:
            common &= set(nxt)
        result.document_ids = sorted(common) if common else []
        # Empty intersection means no authorized overlap — keep [] so retrieval
        # returns nothing rather than falling open.
        if not common:
            result.notes.append("document_id_intersection_empty")

    return result


def resolve_filters(
    *,
    document_id: Optional[str] = None,
    document_ids: Optional[Sequence[str]] = None,
    explicit: Optional[Union[Mapping[str, Any], MetadataFilter]] = None,
    query: Optional[str] = None,
    authorized_document_ids: Optional[Sequence[str]] = None,
    infer: bool = True,
) -> MetadataFilter:
    """
    Build the final filter for a retrieve call.

    ``authorized_document_ids`` (security) always wins via intersection.
    Inferred filters are skipped when they conflict with explicit fields.
    """
    security = None
    if authorized_document_ids is not None:
        security = MetadataFilter(
            document_ids=_uniq(authorized_document_ids),
            source="security",
            notes=["authorized_document_ids"],
        )

    scope = from_document_scope(document_id, document_ids, source="explicit")

    explicit_filter: Optional[MetadataFilter] = None
    if isinstance(explicit, MetadataFilter):
        explicit_filter = explicit
    elif isinstance(explicit, Mapping):
        explicit_filter = from_mapping(explicit, source="explicit")

    inferred: Optional[MetadataFilter] = None
    if infer and query:
        # Do not infer fields already set explicitly.
        blocked = set()
        for f in (scope, explicit_filter):
            if not f:
                continue
            if f.document_ids:
                blocked.add("document_ids")
            if f.chunk_types:
                blocked.add("chunk_type")
            if f.page is not None or f.page_start is not None or f.page_end is not None:
                blocked.add("page")
            if f.section or f.section_id:
                blocked.add("section")
            if f.table_id:
                blocked.add("table_id")
        inferred = infer_filters_from_query(query, blocked_fields=blocked)

    # Precedence: security → explicit mapping → document scope → inferred
    return merge_filters(security, explicit_filter, scope, inferred)


def infer_filters_from_query(
    query: str,
    *,
    blocked_fields: Optional[Iterable[str]] = None,
) -> Optional[MetadataFilter]:
    """
    Conservative query-aware inference.

    Only high-confidence patterns are applied. Uncertain phrases return None
    for that field (and overall None if nothing matched).
    """
    text = (query or "").strip()
    if not text:
        return None

    blocked = set(blocked_fields or [])
    notes: List[str] = []
    chunk_types: Optional[List[str]] = None
    page: Optional[int] = None
    section: Optional[str] = None

    if "page" not in blocked:
        pages = [int(m.group("num")) for m in _PAGE_RE.finditer(text)]
        # Only apply when exactly one page is referenced (avoid "pages 3–5").
        if len(pages) == 1:
            page = pages[0]
            notes.append(f"inferred_page={page}")

    if "chunk_type" not in blocked and _TABLE_INTENT_RE.search(text):
        # Require table noun + a retrieval verb / "containing" cue to avoid
        # filtering every mention of "table" in general questions.
        if re.search(
            r"\b(show|find|list|get|retrieve|search|containing|with|from|in)\b",
            text,
            re.IGNORECASE,
        ):
            chunk_types = ["table"]
            notes.append("inferred_chunk_type=table")

    if "section" not in blocked:
        section = _extract_section_name(text)
        if section:
            notes.append(f"inferred_section={section}")

    if not notes:
        return None

    return MetadataFilter(
        chunk_types=chunk_types,
        page=page,
        section=section,
        section_match="contains" if section else "eq",
        source="inferred",
        notes=notes,
    )


def _extract_section_name(text: str) -> Optional[str]:
    for pattern in (_SECTION_RE, _SECTION_ALT_RE):
        m = pattern.search(text)
        if not m:
            continue
        quoted = m.groupdict().get("quoted")
        named = m.groupdict().get("named")
        raw = (quoted or named or "").strip().strip("\"'“”")
        raw = re.sub(r"\s+", " ", raw).strip(" .,;:")
        # Drop overly vague or tiny names.
        if len(raw) < 3 or len(raw) > 120:
            continue
        if raw.lower() in {"this", "that", "the", "a", "an", "same", "above"}:
            continue
        return raw
    return None


def to_chroma_where(mf: Optional[MetadataFilter]) -> Optional[Dict[str, Any]]:
    """
    Build a Chroma ``where`` clause from pushable fields.

    Section ``contains`` is not expressible in Chroma metadata operators, so it
    is omitted here and applied via ``chunk_matches`` after an over-fetch.
    """
    if mf is None or mf.is_empty():
        return None

    clauses: List[Dict[str, Any]] = []

    if mf.document_ids is not None:
        if len(mf.document_ids) == 0:
            # Impossible match — use a sentinel that cannot exist.
            clauses.append({"document_id": {"$eq": "__no_authorized_documents__"}})
        elif len(mf.document_ids) == 1:
            clauses.append({"document_id": {"$eq": mf.document_ids[0]}})
        else:
            clauses.append({"document_id": {"$in": list(mf.document_ids)}})

    if mf.chunk_types:
        if len(mf.chunk_types) == 1:
            clauses.append({"chunk_type": {"$eq": mf.chunk_types[0]}})
        else:
            clauses.append({"chunk_type": {"$in": list(mf.chunk_types)}})

    if mf.page is not None:
        clauses.append({"page": {"$eq": int(mf.page)}})
    else:
        if mf.page_start is not None:
            clauses.append({"page": {"$gte": int(mf.page_start)}})
        if mf.page_end is not None:
            clauses.append({"page": {"$lte": int(mf.page_end)}})

    if mf.section and mf.section_match == "eq":
        clauses.append({"section": {"$eq": mf.section}})

    if mf.section_id:
        clauses.append({"section_id": {"$eq": mf.section_id}})

    if mf.parent_section_id:
        clauses.append({"parent_section_id": {"$eq": mf.parent_section_id}})

    if mf.table_id:
        clauses.append({"table_id": {"$eq": mf.table_id}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def needs_post_filter(mf: Optional[MetadataFilter]) -> bool:
    """True when some eligibility rule cannot be pushed into Chroma ``where``."""
    if mf is None or mf.is_empty():
        return False
    return mf.has_section_contains()


def chunk_matches(chunk: Mapping[str, Any], mf: Optional[MetadataFilter]) -> bool:
    """Return True if ``chunk`` satisfies all eligibility rules."""
    if mf is None or mf.is_empty():
        return True

    if mf.document_ids is not None:
        doc = str(chunk.get("document_id") or "")
        if not mf.document_ids:
            return False
        if doc not in mf.document_ids:
            return False

    if mf.chunk_types:
        ctype = str(
            chunk.get("chunk_type") or chunk.get("content_type") or ""
        ).strip().lower()
        allowed = {c.lower() for c in mf.chunk_types}
        # Treat table_* variants as table when filtering for tables.
        if "table" in allowed and ctype.startswith("table"):
            pass
        elif ctype not in allowed:
            return False

    if mf.page is not None:
        if not _page_covers(chunk, mf.page):
            return False
    else:
        page_val = _as_int(chunk.get("page"))
        if mf.page_start is not None and page_val is not None and page_val < mf.page_start:
            return False
        if mf.page_end is not None and page_val is not None and page_val > mf.page_end:
            return False

    if mf.section_id:
        if str(chunk.get("section_id") or "") != mf.section_id:
            return False

    if mf.parent_section_id:
        if str(chunk.get("parent_section_id") or "") != mf.parent_section_id:
            return False

    if mf.table_id:
        tid = str(chunk.get("table_id") or "")
        table_ids_raw = chunk.get("table_ids")
        table_ids: List[str] = []
        if isinstance(table_ids_raw, list):
            table_ids = [str(x) for x in table_ids_raw]
        elif isinstance(table_ids_raw, str) and table_ids_raw.strip():
            try:
                import json

                parsed = json.loads(table_ids_raw)
                if isinstance(parsed, list):
                    table_ids = [str(x) for x in parsed]
            except Exception:
                table_ids = [table_ids_raw]
        if tid != mf.table_id and mf.table_id not in table_ids:
            return False

    if mf.section:
        if not _section_matches(chunk, mf.section, mf.section_match):
            return False

    return True


def _page_covers(chunk: Mapping[str, Any], page: int) -> bool:
    page_val = _as_int(chunk.get("page"))
    start = _as_int(chunk.get("page_start"))
    end = _as_int(chunk.get("page_end"))
    if start is not None and end is not None:
        return start <= page <= end
    if page_val is not None:
        return page_val == page
    return False


def _section_matches(chunk: Mapping[str, Any], section: str, mode: str) -> bool:
    needle = section.strip().lower()
    if not needle:
        return True
    haystacks = [
        _norm_str(chunk.get("section")),
        _norm_str(chunk.get("subsection")),
        _norm_str(chunk.get("section_path")),
    ]
    if mode == "eq":
        return any(h.lower() == needle for h in haystacks if h)
    return any(needle in h.lower() for h in haystacks if h)


def filter_chunks(
    chunks: Sequence[Mapping[str, Any]],
    mf: Optional[MetadataFilter],
) -> List[Dict[str, Any]]:
    """Apply ``chunk_matches`` and return a new list of dicts."""
    if mf is None or mf.is_empty():
        return [dict(c) for c in chunks]
    return [dict(c) for c in chunks if chunk_matches(c, mf)]


def to_legacy_document_args(
    mf: Optional[MetadataFilter],
) -> Dict[str, Any]:
    """Map a MetadataFilter back to document_id / document_ids kwargs."""
    if mf is None or not mf.document_ids:
        return {"document_id": None, "document_ids": None}
    if len(mf.document_ids) == 1:
        return {"document_id": mf.document_ids[0], "document_ids": None}
    return {"document_id": None, "document_ids": list(mf.document_ids)}
