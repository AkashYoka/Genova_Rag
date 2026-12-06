"""
BM25 keyword search via rank_bm25 (one pickle per document).

Storage path pattern (exact):
  {CHROMA_PERSIST_DIR}/bm25/{user_id_with_underscores}/{document_id}.pkl
Default CHROMA_PERSIST_DIR = "./data/chroma_db_ollama_nomic"

Ask-time: ``retriever.retrieve`` imports ``query_bm25`` when USE_HYBRID_SEARCH=True.
Differs from vector search: scores raw token overlap, not embedding similarity.

Common example question:
  "According to the schedule table, what value applies for the
   stated parameters?"
"""
import os
import glob
import hashlib
import hmac
import pickle
import logging
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional, Tuple, TYPE_CHECKING

from app.config import get_settings

if TYPE_CHECKING:
    from app.rag.retrieval.metadata_filters import MetadataFilter

_BM25_BLOB_MAGIC = b"BM25HMAC1\n"

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None

logger = logging.getLogger(__name__)
settings = get_settings()

# Process-local LRU: path -> (mtime_ns, size, data). Thread-safe.
_BM25_CACHE: "OrderedDict[str, Tuple[int, int, Dict[str, Any]]]" = OrderedDict()
_BM25_CACHE_LOCK = threading.RLock()
_BM25_CACHE_STATS = {"hits": 0, "misses": 0, "loads_ms": 0.0}


def bm25_cache_stats() -> Dict[str, Any]:
    """Return cache hit/miss counters for latency benches."""
    with _BM25_CACHE_LOCK:
        return {
            "size": len(_BM25_CACHE),
            "hits": int(_BM25_CACHE_STATS["hits"]),
            "misses": int(_BM25_CACHE_STATS["misses"]),
            "loads_ms": round(float(_BM25_CACHE_STATS["loads_ms"]), 2),
            "max_entries": int(getattr(settings, "BM25_CACHE_MAX_ENTRIES", 512) or 0),
        }


def clear_bm25_cache() -> None:
    """Drop all cached pickles (tests / after bulk delete)."""
    with _BM25_CACHE_LOCK:
        _BM25_CACHE.clear()
        _BM25_CACHE_STATS["hits"] = 0
        _BM25_CACHE_STATS["misses"] = 0
        _BM25_CACHE_STATS["loads_ms"] = 0.0


def _cache_max() -> int:
    return int(getattr(settings, "BM25_CACHE_MAX_ENTRIES", 512) or 0)


def _invalidate_cache_path(path: str) -> None:
    key = os.path.abspath(path)
    with _BM25_CACHE_LOCK:
        _BM25_CACHE.pop(key, None)


def _bm25_hmac_key() -> bytes:
    # Prefer dedicated field-encryption material; fall back to JWT secret.
    material = (
        getattr(settings, "FIELD_ENCRYPTION_KEY", None)
        or settings.SECRET_KEY
        or "bm25-dev-only"
    )
    return hashlib.sha256(str(material).encode("utf-8")).digest()


def _dump_signed_bm25(path: str, data: Dict[str, Any]) -> None:
    """Serialize BM25 state with an HMAC so forged pickles cannot be loaded."""
    payload = pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)
    digest = hmac.new(_bm25_hmac_key(), payload, hashlib.sha256).digest()
    with open(path, "wb") as f:
        f.write(_BM25_BLOB_MAGIC)
        f.write(digest)
        f.write(payload)
    _invalidate_cache_path(path)


def _read_signed_bm25_from_disk(path: str) -> Optional[Dict[str, Any]]:
    """Load HMAC-signed BM25 blobs only. Unsigned/legacy pickles are rejected."""
    try:
        with open(path, "rb") as f:
            blob = f.read()
    except OSError as e:
        logger.error("Failed to read BM25 index from %s: %s", path, e)
        return None

    if not blob.startswith(_BM25_BLOB_MAGIC):
        logger.error(
            "Rejecting unsigned/legacy BM25 pickle at %s (re-ingest required)",
            path,
        )
        return None

    body = blob[len(_BM25_BLOB_MAGIC) :]
    if len(body) < 32:
        logger.error("Truncated BM25 blob at %s", path)
        return None
    digest, payload = body[:32], body[32:]
    expected = hmac.new(_bm25_hmac_key(), payload, hashlib.sha256).digest()
    if not hmac.compare_digest(digest, expected):
        logger.error("BM25 HMAC mismatch at %s — possible tampering", path)
        return None
    try:
        data = pickle.loads(payload)
    except Exception as e:
        logger.error("Failed to unpickle signed BM25 index from %s: %s", path, e)
        return None
    if not isinstance(data, dict) or "bm25" not in data or "chunks" not in data:
        logger.error("Malformed BM25 payload at %s", path)
        return None
    return data


def _load_signed_bm25(path: str) -> Optional[Dict[str, Any]]:
    """Load BM25 pickle with optional process-local LRU (mtime+size identity)."""
    abs_path = os.path.abspath(path)
    max_entries = _cache_max()
    try:
        st = os.stat(abs_path)
        mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
        size = int(st.st_size)
    except OSError as e:
        logger.error("Failed to stat BM25 index from %s: %s", path, e)
        return None

    if max_entries > 0:
        with _BM25_CACHE_LOCK:
            cached = _BM25_CACHE.get(abs_path)
            if cached is not None:
                c_mtime, c_size, c_data = cached
                if c_mtime == mtime_ns and c_size == size:
                    _BM25_CACHE.move_to_end(abs_path)
                    _BM25_CACHE_STATS["hits"] += 1
                    return c_data
                _BM25_CACHE.pop(abs_path, None)

    t0 = time.perf_counter()
    data = _read_signed_bm25_from_disk(abs_path)
    load_ms = (time.perf_counter() - t0) * 1000.0
    if data is None:
        return None

    if max_entries > 0:
        with _BM25_CACHE_LOCK:
            _BM25_CACHE[abs_path] = (mtime_ns, size, data)
            _BM25_CACHE.move_to_end(abs_path)
            while len(_BM25_CACHE) > max_entries:
                _BM25_CACHE.popitem(last=False)
            _BM25_CACHE_STATS["misses"] += 1
            _BM25_CACHE_STATS["loads_ms"] += load_ms
    else:
        with _BM25_CACHE_LOCK:
            _BM25_CACHE_STATS["misses"] += 1
            _BM25_CACHE_STATS["loads_ms"] += load_ms
    return data


_EX_Q = (
    "According to the schedule table, what value applies for the stated parameters?"
)
_EX_DOC = "document-id"
_EX_USER = "user-id"
_EX_FILE = "document.pdf"

# Minimal English stopwords for cross-doc BM25. Keep domain tokens (mg, dose,
# not, no, …) — removing them hurts label/PI search more than it helps IDF.
_BM25_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "with",
        "as",
        "by",
        "at",
        "from",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "into",
        "than",
        "then",
        "what",
        "which",
        "who",
        "whom",
        "how",
        "when",
        "where",
        "why",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "may",
        "might",
        "will",
        "shall",
        "about",
        "above",
        "after",
        "before",
        "between",
        "under",
        "over",
        "again",
        "further",
        "once",
        "here",
        "there",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "only",
        "own",
        "same",
        "so",
        "too",
        "very",
        "just",
        "also",
    }
)


def get_bm25_dir(user_id: str) -> str:
    """Ensure and return ``.../bm25/{clean_user_id}/``.

    Exact example
    -------------
    user_id=_EX_USER
    → "./data/chroma_db_ollama_nomic/bm25/f3d989fb_79af_4fe2_9360_12b06772348c"
    (creates directory if missing)
    """
    clean_id = user_id.replace("-", "_")
    path = os.path.join(settings.CHROMA_PERSIST_DIR, "bm25", clean_id)
    os.makedirs(path, exist_ok=True)
    return path

def get_bm25_path(user_id: str, document_id: str) -> str:
    """Return ``{get_bm25_dir(user_id)}/{document_id}.pkl``.

    Exact example
    -------------
    → ".../bm25/f3d989fb_.../8c57d30c-9568-4437-b51f-b52d9ac495d1.pkl"
    """
    return os.path.join(get_bm25_dir(user_id), f"{document_id}.pkl")

def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokens with light English stopword removal.

    Exact example (the shared question)
    -----------------------------------
    IN:  _EX_Q
    OUT: [
      "according", "schedule", "table", "value",
      "applies", "stated", "parameters",
    ]
    Note: hyphenated tokens split on ``\\w+`` boundaries.

    Exact example (label chunk text, ILLUSTRATIVE)
    ----------------------------------------------
    IN:  "150 mg or 300 mg every 4 weeks"
    OUT: ["150", "mg", "300", "mg", "every", "4", "weeks"]

    Next: BM25Okapi corpus tokens at index time; query tokens in ``query_bm25``.
    """
    return [
        tok
        for tok in re.findall(r"\w+", (text or "").lower())
        if tok not in _BM25_STOPWORDS and (len(tok) > 1 or tok.isdigit())
    ]


def _normalize_doc_bm25_scores(
    results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Max-normalize scores within one document before cross-doc merge.

    Per-document BM25Okapi IDF is not comparable across pickles. Dividing by
    each doc's peak score keeps rank order inside the doc while letting each
    document's best hit compete fairly for the global top-k pool (instead of
    one long PDF's raw-score tail crowding out other docs' heads).
    """
    if not results:
        return results
    peak = max(float(r.get("score") or 0.0) for r in results)
    if peak <= 0:
        return results
    out: List[Dict[str, Any]] = []
    for row in results:
        item = dict(row)
        raw = float(row.get("score") or 0.0)
        item["bm25_raw_score"] = raw
        item["score"] = raw / peak
        out.append(item)
    return out


def _merge_cross_doc_bm25(
    per_doc_results: List[List[Dict[str, Any]]],
    *,
    top_k: int,
) -> List[Dict[str, Any]]:
    """Normalize each doc's hits, then take a global top-k by normalized score."""
    merged: List[Dict[str, Any]] = []
    for results in per_doc_results:
        merged.extend(_normalize_doc_bm25_scores(results))
    merged.sort(
        key=lambda x: (
            float(x.get("score") or 0.0),
            float(x.get("bm25_raw_score") or 0.0),
        ),
        reverse=True,
    )
    return merged[: max(0, int(top_k))]

def store_bm25_index(chunks: List[Dict[str, Any]], document_id: str, filename: str, user_id: str):
    """Build BM25Okapi over chunk texts and pickle ``{bm25, chunks}``.

    Exact example
    -------------
    chunks = [{
      "text": "Recommended schedule value: 300 SC every 4 weeks.",
      "page": 9, "chunk_index": 42,
    }]  # ILLUSTRATIVE
    tokenized_texts = [tokenize(chunks[0]["text"]), ...]
    bm25 = BM25Okapi(tokenized_texts)
    formatted_chunks[0]["id"] = f"{document_id}_42"
    pickle → get_bm25_path(user_id, document_id)

    Fallback: if BM25Okapi is None (package missing) → log warning and return.
    Empty chunks → return without writing.

    Called from: vectorstore.store_chunks.
    """
    if BM25Okapi is None:
        logger.warning("rank_bm25 is not installed; skipping BM25 index storage")
        return

    if not chunks:
        return

    texts = [chunk["text"] for chunk in chunks]
    tokenized_texts = [tokenize(text) for text in texts]
    bm25 = BM25Okapi(tokenized_texts)

    # Format chunks to match vectorstore output
    formatted_chunks = []
    for chunk in chunks:
        chunk_idx = chunk.get("chunk_index")
        chunk_id = f"{document_id}_{chunk_idx}" if chunk_idx is not None else None
        formatted = {
            "id": chunk_id,
            "text": chunk["text"],
            "filename": filename,
            "document_id": document_id,
            "page": chunk.get("page", 1),
        }
        for key in (
            "page_start",
            "page_end",
            "section",
            "subsection",
            "content_type",
            "extraction_method",
            "ocr_confidence",
            "table_part",
            "table_index",
            "table_id",
            "layout_metadata",
            "table_json",
            "bbox",
            "section_id",
            "parent_section_id",
            "section_level",
            "section_path",
            "source_block_ids",
            "table_ids",
            "index_version",
            "token_count",
            "chunk_type",
            "index_kind",
            "row_index",
            "table_needs_verification",
        ):
            value = chunk.get(key)
            if value not in (None, ""):
                formatted[key] = value
        formatted_chunks.append(formatted)

    data = {
        "bm25": bm25,
        "chunks": formatted_chunks
    }

    path = get_bm25_path(user_id, document_id)
    try:
        _dump_signed_bm25(path, data)
        logger.info(f"Stored BM25 index for document {document_id}")
    except Exception as e:
        logger.error(f"Failed to store BM25 index for {document_id}: {e}")

def _query_single_index(
    path: str,
    tokenized_query: List[str],
    top_k: int,
    filters: Optional["MetadataFilter"] = None,
) -> List[Dict[str, Any]]:
    """Score one pickle; return up to top_k *eligible* chunks with score > 0.

    Metadata eligibility is applied to the full scored corpus *before* the
    top_k truncation so restricted fields cannot be starved by unrestricted hits.
    """
    if not os.path.exists(path):
        return []

    data = _load_signed_bm25(path)
    if not data:
        return []

    bm25 = data["bm25"]
    chunks = data["chunks"]

    scores = bm25.get_scores(tokenized_query)

    from app.rag.retrieval.metadata_filters import chunk_matches

    eligible = [
        i
        for i in range(len(chunks))
        if chunk_matches(chunks[i], filters)
    ]
    top_indices = sorted(eligible, key=lambda i: scores[i], reverse=True)[:top_k]

    results = []
    for i in top_indices:
        if scores[i] > 0:
            chunk = chunks[i].copy()
            chunk["score"] = float(scores[i])
            results.append(chunk)

    return results


def _query_worker_count(n_paths: int) -> int:
    configured = int(getattr(settings, "BM25_QUERY_WORKERS", 8) or 1)
    if configured <= 1 or n_paths <= 1:
        return 1
    return max(1, min(configured, n_paths))


def _query_many_paths(
    paths: List[str],
    tokenized_query: List[str],
    top_k: int,
    filters: Optional["MetadataFilter"] = None,
) -> List[Dict[str, Any]]:
    """Score many pickles (serial or thread-pooled), then cross-doc merge."""
    existing = [p for p in paths if os.path.exists(p)]
    if not existing:
        return []

    workers = _query_worker_count(len(existing))
    per_doc: List[List[Dict[str, Any]]] = []
    if workers == 1:
        for path in existing:
            per_doc.append(
                _query_single_index(path, tokenized_query, top_k, filters=filters)
            )
    else:
        # Preserve path order so merge is deterministic across runs.
        slots: List[Optional[List[Dict[str, Any]]]] = [None] * len(existing)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _query_single_index,
                    path,
                    tokenized_query,
                    top_k,
                    filters,
                ): idx
                for idx, path in enumerate(existing)
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    slots[idx] = fut.result()
                except Exception as exc:
                    logger.warning("BM25 parallel score failed for path idx=%s: %s", idx, exc)
                    slots[idx] = []
        per_doc = [row or [] for row in slots]
    return _merge_cross_doc_bm25(per_doc, top_k=top_k)


def query_bm25(
    query: str,
    user_id: str,
    document_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
    top_k: int = 10,
    filters: Optional["MetadataFilter"] = None,
) -> List[Dict[str, Any]]:
    """Keyword search scoped like vectorstore filters (+ optional metadata filter).

    Document scope (pickle selection) comes from ``document_id`` / ``document_ids``
    or from ``filters.document_ids``. Chunk-level metadata is applied inside each
    pickle *before* top_k.
    """
    if BM25Okapi is None:
        return []

    tokenized_query = tokenize(query)

    # Prefer explicit document args; fall back to filter document scope.
    effective_id = document_id
    effective_ids = document_ids
    if filters is not None and filters.document_ids is not None:
        if not effective_id and not effective_ids:
            if len(filters.document_ids) == 1:
                effective_id = filters.document_ids[0]
            else:
                effective_ids = list(filters.document_ids)
        elif filters.document_ids == []:
            return []

    if effective_id:
        path = get_bm25_path(user_id, effective_id)
        return _query_single_index(path, tokenized_query, top_k, filters=filters)

    if effective_ids is not None:
        if not effective_ids:
            return []
        paths = [get_bm25_path(user_id, doc_id) for doc_id in effective_ids]
        return _query_many_paths(paths, tokenized_query, top_k, filters=filters)

    user_dir = get_bm25_dir(user_id)
    paths = sorted(glob.glob(os.path.join(user_dir, "*.pkl")))
    return _query_many_paths(paths, tokenized_query, top_k, filters=filters)

def delete_bm25_index(document_id: str, user_id: str):
    """Remove one document pickle if present."""
    path = get_bm25_path(user_id, document_id)
    _invalidate_cache_path(path)
    if os.path.exists(path):
        try:
            os.remove(path)
            logger.info(f"Deleted BM25 index for document {document_id}")
        except Exception as e:
            logger.warning(f"Error deleting BM25 index: {e}")

def delete_user_bm25_indexes(user_id: str):
    """Remove all pickles and the user BM25 directory."""
    user_dir = get_bm25_dir(user_id)
    if os.path.exists(user_dir):
        try:
            for path in glob.glob(os.path.join(user_dir, "*.pkl")):
                _invalidate_cache_path(path)
                os.remove(path)
            os.rmdir(user_dir)
            logger.info(f"Deleted BM25 directory for user {user_id}")
        except Exception as e:
            logger.warning(f"Error deleting BM25 directory for user {user_id}: {e}")


# =============================================================================
# PIPELINE FLOW WITH EXACT EXAMPLE
# =============================================================================
#
# A. Actual input
#    query: str = _EX_Q
#    user_id / document_id as above; top_k=20 from retrieve
#
# B. Function chain
#    tokenize(query)
#      → ["according","to","the","schedule",...]
#    query_bm25 → get_bm25_path → _query_single_index
#      → bm25.get_scores(tokens) → top indices with score>0
#
# C. Before → after
#    BEFORE: natural-language question string
#    AFTER:  lexical hit list with RAW BM25 scores (often ~1–10, ILLUSTRATIVE)
#
# D. Code truth
#    Scores are NOT normalized to 0–1 (comment in _query_single_index).
#    Hybrid fusion ignores score magnitude and uses rank via rrf_merge.
#
# Next: retriever.rrf_merge(vector_results, bm25_results, k=settings.RRF_K)
# =============================================================================
