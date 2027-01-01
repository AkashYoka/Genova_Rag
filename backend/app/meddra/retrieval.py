"""Hybrid terminology retrieval: exact, lexical, fuzzy, and semantic."""

from __future__ import annotations

import logging
import re
import threading
import time
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any

import numpy as np

from app.meddra import db
from app.meddra.embeddings import Embedder
from app.meddra.hierarchy import hierarchy_for_code
from app.meddra.index_embeddings import load_embedding_matrix
from app.meddra.mapping_runtime import MappingError
from app.meddra.normalize import hyphen_fold, normalize_phrase

logger = logging.getLogger(__name__)

_CACHE: dict[int, dict[str, Any]] = {}


def _embedding_signature(release_id: int) -> tuple[int, int]:
    row = db.query_one(
        "SELECT COUNT(*) AS n, COALESCE(MAX(rowid), 0) AS last FROM embeddings WHERE release_id = ?",
        (release_id,),
    )
    return (int(row["n"]), int(row["last"]))


def _load_vectors(release_id: int) -> dict[str, Any]:
    signature = _embedding_signature(release_id)
    ids, codes, levels, matrix = load_embedding_matrix(release_id)
    norms = np.linalg.norm(matrix, axis=1) if matrix is not None else None
    return {
        "embed_ids": ids,
        "embed_codes": codes,
        "embed_levels": levels,
        "matrix": matrix,
        "norms": norms,
        "signature": signature,
        "checked_at": time.monotonic(),
    }


_CACHE_LOCK = threading.RLock()


def _release_cache(release_id: int) -> dict[str, Any]:
    with _CACHE_LOCK:
        return _load_release_cache(release_id)


def _load_release_cache(release_id: int) -> dict[str, Any]:
    cached = _CACHE.get(release_id)
    if cached:
        # Pick up embeddings written by the separate indexing process.
        if time.monotonic() - cached["checked_at"] >= 30:
            if _embedding_signature(release_id) != cached["signature"]:
                cached = {**cached, **_load_vectors(release_id)}
                cached.pop("mapping_mask", None)
                _CACHE[release_id] = cached
            else:
                cached["checked_at"] = time.monotonic()
        return cached
    names = db.query(
        "SELECT term_code, term_name, name_lower, term_level, current_flag, pt_code FROM term_index WHERE release_id = ?",
        (release_id,),
    )
    by_name: dict[str, list[dict[str, Any]]] = {}
    by_code: dict[str, dict[str, Any]] = {}
    for row in names:
        item = dict(row)
        by_name.setdefault(item["name_lower"], []).append(item)
        # Prefer LLT when the same code exists at LLT and PT.
        existing = by_code.get(item["term_code"])
        if existing is None or item["term_level"] == "LLT":
            by_code[item["term_code"]] = item
    cached = {
        "by_name": by_name,
        "by_code": by_code,
        "rows": [dict(row) for row in names],
        **_load_vectors(release_id),
    }
    _CACHE[release_id] = cached
    return cached


def clear_cache() -> None:
    _CACHE.clear()


def _enrich(item: dict[str, Any], release_id: int, method: str, score: float) -> dict[str, Any]:
    hierarchy = hierarchy_for_code(item["term_code"], release_id)
    return {
        "code": item["term_code"],
        "term": item["term_name"],
        "level": item["term_level"],
        "current_flag": item["current_flag"],
        "pt_code": item.get("pt_code"),
        "match_method": method,
        "score": round(float(score), 4),
        "hierarchy": hierarchy,
    }


def exact_code(query: str, release_id: int) -> list[dict[str, Any]]:
    code = query.strip()
    if not re.fullmatch(r"\d{8}", code):
        return []
    cache = _release_cache(release_id)
    item = cache["by_code"].get(code)
    if not item:
        return []
    return [_enrich(item, release_id, "exact_code", 1.0)]


def exact_term(query: str, release_id: int) -> list[dict[str, Any]]:
    key = normalize_phrase(query)
    cache = _release_cache(release_id)
    hits = cache["by_name"].get(key, [])
    results = []
    for item in hits:
        score = 0.99 if item["current_flag"] == "Y" else 0.9
        results.append(_enrich(item, release_id, "exact_term", score))
    results.sort(key=lambda row: (0 if row["level"] == "LLT" else 1, -row["score"]))
    return results


def lexical_search(query: str, release_id: int, limit: int = 25) -> list[dict[str, Any]]:
    key = normalize_phrase(query)
    if not key:
        return []
    tokens = [tok for tok in re.findall(r"[a-z0-9]+", key) if tok]
    if not tokens:
        return []
    match = " ".join(f"{tok}*" for tok in tokens[:8])
    try:
        rows = db.query(
            """
            SELECT term_code, term_name, term_level, release_id
            FROM term_fts
            WHERE term_fts MATCH ? AND release_id = ?
            LIMIT ?
            """,
            (match, str(release_id), limit * 3),
        )
    except Exception as exc:
        logger.warning("FTS query failed: %s", exc)
        rows = []
    cache = _release_cache(release_id)
    results = []
    seen = set()
    for rank, row in enumerate(rows, start=1):
        item = cache["by_code"].get(row["term_code"])
        if not item or (row["term_code"], row["term_level"]) in seen:
            continue
        # Keep the level returned by FTS when a code exists at multiple levels.
        level_row = db.query_one(
            """
            SELECT * FROM term_index
            WHERE release_id = ? AND term_code = ? AND term_level = ?
            """,
            (release_id, row["term_code"], row["term_level"]),
        )
        item = dict(level_row) if level_row else item
        seen.add((item["term_code"], item["term_level"]))
        score = 1.0 / (1.0 + rank)
        if item["current_flag"] != "Y":
            score *= 0.8
        results.append(_enrich(item, release_id, "lexical", score))
        if len(results) >= limit:
            break
    return results


def fuzzy_search(query: str, release_id: int, limit: int = 15) -> list[dict[str, Any]]:
    key = normalize_phrase(query)
    if len(key) < 3:
        return []
    cache = _release_cache(release_id)
    prefix = key[:3]
    pool = [row for row in cache["rows"] if row["name_lower"].startswith(prefix) or key in row["name_lower"]]
    if len(pool) < 40:
        pool = [row for row in cache["rows"] if prefix[:2] in row["name_lower"]][:4000]
    scored = []
    for row in pool:
        ratio = SequenceMatcher(None, key, row["name_lower"]).ratio()
        if ratio >= 0.72:
            scored.append((ratio, row))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [_enrich(row, release_id, "fuzzy", score) for score, row in scored[:limit]]


def semantic_search(query: str, release_id: int, limit: int = 15) -> list[dict[str, Any]]:
    cache = _release_cache(release_id)
    matrix = cache["matrix"]
    if matrix is None:
        return []
    embedder = Embedder()
    try:
        vector = np.asarray(embedder.embed_query(query), dtype=np.float32)
    except Exception as exc:
        logger.warning("Semantic query embedding failed: %s", exc)
        return []
    if vector.shape[0] != matrix.shape[1]:
        logger.warning("Embedding dimension mismatch; skip semantic search")
        return []
    denom = cache["norms"] * (np.linalg.norm(vector) or 1.0)
    scores = (matrix @ vector) / np.clip(denom, 1e-8, None)
    top_idx = np.argsort(scores)[::-1][: limit * 2]
    threshold = 0.45
    if embedder.provider == "bedrock" and len(top_idx):
        # Titan returns lower cosine scores for short phrases against hierarchy-rich chunks.
        best = float(scores[int(top_idx[0])])
        threshold = max(0.23, best - 0.08)
    results = []
    for idx in top_idx:
        code = cache["embed_codes"][int(idx)]
        level = cache["embed_levels"][int(idx)]
        row = db.query_one(
            "SELECT * FROM term_index WHERE release_id = ? AND term_code = ? AND term_level = ?",
            (release_id, code, level),
        )
        if not row:
            continue
        score = float(scores[int(idx)])
        if score < threshold:
            continue
        results.append(_enrich(dict(row), release_id, "semantic", score))
        if len(results) >= limit:
            break
    return results


def hybrid_search(
    query: str,
    release_id: int,
    levels: list[str] | None = None,
    limit: int = 20,
    include_non_current: bool = False,
) -> list[dict[str, Any]]:
    buckets = [
        exact_code(query, release_id),
        exact_term(query, release_id),
        lexical_search(query, release_id, limit=limit),
        fuzzy_search(query, release_id, limit=limit),
        semantic_search(query, release_id, limit=limit),
    ]
    rrf: dict[tuple[str, str], dict[str, Any]] = {}
    for bucket in buckets:
        for rank, item in enumerate(bucket, start=1):
            key = (item["code"], item["level"])
            contrib = 1.0 / (60 + rank)
            method_boost = {
                "exact_code": 1.0,
                "exact_term": 0.8,
                "lexical": 0.35,
                "fuzzy": 0.2,
                "semantic": 0.15,
            }.get(item["match_method"], 0.1)
            if key not in rrf:
                rrf[key] = {**item, "score": contrib + method_boost, "methods": [item["match_method"]]}
            else:
                rrf[key]["score"] += contrib + method_boost
                if item["match_method"] not in rrf[key]["methods"]:
                    rrf[key]["methods"].append(item["match_method"])
                if item["match_method"] in {"exact_code", "exact_term"}:
                    rrf[key]["match_method"] = item["match_method"]
    results = list(rrf.values())
    if levels:
        allowed = {level.upper() for level in levels}
        results = [row for row in results if row["level"] in allowed]
    if not include_non_current:
        results = [row for row in results if row["current_flag"] == "Y" or row["match_method"] == "exact_code"]
    results.sort(key=lambda row: row["score"], reverse=True)
    return results[:limit]


def mapping_exact(text: str, release_id: int) -> list[dict[str, Any]]:
    """Find current LLT/PT records without contacting an embedding service."""
    cache = _release_cache(release_id)
    with _CACHE_LOCK:
        index = cache.get("mapping_names")
        folded_index = cache.get("mapping_folded")
        ambiguous = cache.get("mapping_folded_ambiguous")
        if index is None or folded_index is None or ambiguous is None:
            index = {}
            folded_index = {}
            folded_names: dict[str, set[str]] = {}
            for row in cache["rows"]:
                if row["term_level"] in {"LLT", "PT"} and row["current_flag"] == "Y":
                    name = row["name_lower"].strip().casefold()
                    index.setdefault(name, []).append(row)
                    key = hyphen_fold(name)
                    folded_index.setdefault(key, []).append(row)
                    folded_names.setdefault(key, set()).add(name)
            cache["mapping_names"] = index
            cache["mapping_folded"] = folded_index
            cache["mapping_folded_ambiguous"] = {
                key for key, names in folded_names.items() if len(names) > 1
            }
            ambiguous = cache["mapping_folded_ambiguous"]
    value = text.strip().casefold()
    rows = list(index.get(value, []))
    method = "exact_term"
    if re.fullmatch(r"\d{8}", value):
        rows = [
            dict(row) for row in db.query(
                """SELECT * FROM term_index WHERE release_id = ? AND term_code = ?
                   AND term_level IN ('LLT','PT') AND current_flag = 'Y'""",
                (release_id, value),
            )
        ]
        method = "exact_code"
    elif not rows:
        folded = hyphen_fold(text)
        if folded and folded not in ambiguous:
            rows = list(folded_index.get(folded, []))
    rows.sort(key=lambda row: 0 if row["term_level"] == "LLT" else 1)
    return [dict(row, method=method) for row in rows]


def mapping_candidates(
    original: str,
    optimized: str,
    release_id: int,
    vector: list[float] | None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Retrieve current LLTs, converting retrieved PTs to their official LLTs."""
    cache = _release_cache(release_id)
    buckets: list[list[tuple[dict[str, Any], str, float]]] = []

    def row_for(code: str, level: str) -> dict[str, Any] | None:
        row = db.query_one(
            """SELECT term_code, term_name, name_lower, term_level, current_flag, pt_code
               FROM term_index WHERE release_id = ? AND term_code = ? AND term_level = ?""",
            (release_id, code, level),
        )
        return dict(row) if row else None

    queries = list(dict.fromkeys(q.strip() for q in (original, optimized) if q and q.strip()))
    for query_text in queries:
        exact = mapping_exact(query_text, release_id)
        buckets.append([(row, row["method"], 1.0) for row in exact])

        normalized = normalize_phrase(query_text)
        lookup_names = [normalized, hyphen_fold(query_text), hyphen_fold(normalized)]
        seen_names = {query_text.strip().casefold()}
        for lookup in lookup_names:
            if not lookup or lookup in seen_names:
                continue
            seen_names.add(lookup)
            rows = db.query(
                """SELECT * FROM term_index WHERE release_id = ? AND name_lower = ?
                   AND term_level IN ('LLT','PT') AND current_flag = 'Y'""",
                (release_id, lookup),
            )
            buckets.append([(dict(row), "normalized", 0.95) for row in rows])

        tokens = [t for t in re.findall(r"[a-z0-9]+", normalized) if t]
        content = [t for t in tokens if t not in {"the", "a", "an", "of", "and", "or", "to", "in", "on"}]
        searches = []
        if tokens:
            searches.append(" ".join(f'term_name : "{t}"*' for t in tokens[:8]))
        if len(content) > 1:
            searches.append(" OR ".join(f'term_name : "{t}"' for t in content[:8]))
        for match in searches:
            try:
                rows = db.query(
                    """
                    SELECT t.term_code, t.term_name, t.name_lower, t.term_level, t.current_flag, t.pt_code
                    FROM term_fts
                    JOIN term_index t ON t.release_id = ? AND t.term_code = term_fts.term_code
                         AND t.term_level = term_fts.term_level
                    WHERE term_fts MATCH ? AND term_fts.release_id = ?
                      AND t.term_level IN ('LLT','PT') AND t.current_flag = 'Y'
                    ORDER BY bm25(term_fts), length(t.term_name)
                    LIMIT 20
                    """,
                    (release_id, match, str(release_id)),
                )
            except Exception as exc:
                logger.warning("Mapping lexical search failed: %s", exc.__class__.__name__)
                rows = []
            buckets.append([(dict(row), "lexical", 1.0 / (1 + rank)) for rank, row in enumerate(rows, 1)])

        if len(normalized) >= 3 and not exact:
            prefix = normalized[:3]
            pool = [
                row for row in cache["rows"]
                if row["term_level"] == "LLT" and row["current_flag"] == "Y"
                and (row["name_lower"].startswith(prefix) or normalized in row["name_lower"])
            ]
            scored = []
            for row in pool:
                name = row["name_lower"]
                if abs(len(name) - len(normalized)) > max(8, len(normalized)):
                    continue
                matcher = SequenceMatcher(None, normalized, name)
                if matcher.real_quick_ratio() < 0.72 or matcher.quick_ratio() < 0.72:
                    continue
                ratio = matcher.ratio()
                if ratio >= 0.72:
                    scored.append((ratio, row))
            scored.sort(key=lambda pair: pair[0], reverse=True)
            buckets.append([(dict(row), "fuzzy", score) for score, row in scored[:8]])

    if vector is not None:
        matrix = cache["matrix"]
        if matrix is None:
            raise MappingError("The MedDRA vector index is empty. Build the embedding index before mapping.")
        vec = np.asarray(vector, dtype=np.float32)
        if vec.ndim != 1 or vec.shape[0] != matrix.shape[1] or not np.isfinite(vec).all():
            raise MappingError("Query embedding does not match the MedDRA vector index.", "embedding_mismatch")
        with _CACHE_LOCK:
            mask = cache.get("mapping_mask")
            if mask is None or len(mask) != len(cache["embed_levels"]):
                mask = np.fromiter(
                    (level in {"LLT", "PT"} for level in cache["embed_levels"]),
                    dtype=bool, count=len(cache["embed_levels"]),
                )
                cache["mapping_mask"] = mask
        denom = np.clip(cache["norms"] * (float(np.linalg.norm(vec)) or 1.0), 1e-8, None)
        scores = (matrix @ vec) / denom
        scores = np.where(mask, scores, -np.inf)
        count = min(len(scores), limit * 3)
        if count:
            top = np.argpartition(scores, -count)[-count:]
            top = top[np.argsort(scores[top])[::-1]]
            best = float(scores[int(top[0])])
            from app.meddra.embeddings import resolve_provider
            threshold = max(0.23, best - 0.15) if resolve_provider() == "bedrock" else 0.35
            semantic = []
            for idx in top:
                score = float(scores[int(idx)])
                if not np.isfinite(score) or score < threshold:
                    continue
                row = row_for(cache["embed_codes"][int(idx)], cache["embed_levels"][int(idx)])
                if row and row["current_flag"] == "Y":
                    semantic.append((row, "semantic", score))
            buckets.append(semantic)

    merged: dict[str, dict[str, Any]] = {}
    weights = {"exact_code": 2.0, "exact_term": 1.8, "normalized": 1.2,
               "lexical": 0.25, "fuzzy": 0.15, "semantic": 0.35}
    for bucket in buckets:
        for rank, (row, method, score) in enumerate(bucket, 1):
            llt_code = row["term_code"]
            if row["term_level"] == "PT":
                # The LLT sharing the PT code is the official equivalent LLT.
                llt = db.query_one(
                    "SELECT * FROM llt WHERE release_id = ? AND llt_code = ? AND pt_code = ? AND llt_currency = 'Y'",
                    (release_id, row["term_code"], row["term_code"]),
                )
                if not llt:
                    continue
                llt_code = llt["llt_code"]
            llt = db.query_one(
                """SELECT l.llt_code, l.llt_name, l.pt_code, p.pt_name, p.primary_soc_code
                   FROM llt l JOIN pt p ON p.release_id = l.release_id AND p.pt_code = l.pt_code
                   WHERE l.release_id = ? AND l.llt_code = ? AND l.llt_currency = 'Y'""",
                (release_id, llt_code),
            )
            if not llt:
                continue
            contribution = 1.0 / (60 + rank) + weights.get(method, 0.1)
            item = merged.get(llt_code)
            if item is None:
                item = {
                    "code": llt["llt_code"],
                    "term": llt["llt_name"],
                    "level": "LLT",
                    "pt_code": llt["pt_code"],
                    "pt_name": llt["pt_name"],
                    "match_method": method,
                    "methods": [method],
                    "score": 0.0,
                    "current_flag": "Y",
                }
                merged[llt_code] = item
            item["score"] += contribution
            if method not in item["methods"]:
                item["methods"].append(method)
            if weights.get(method, 0) > weights.get(item["match_method"], 0):
                item["match_method"] = method

    original_exact = {row["term_code"] for row in mapping_exact(original, release_id)}
    for item in merged.values():
        if item["code"] in original_exact:
            item["score"] += 2.0
        elif item["match_method"] in {"exact_code", "exact_term"}:
            # An exact match to a rewritten query is still a semantic mapping of the input.
            item["match_method"] = "normalized"
        warning = _mapping_specificity(original, item)
        item["warning"] = warning
        if warning:
            item["score"] -= 0.15
        item["score"] = round(item["score"], 4)

    ranked = sorted(merged.values(), key=lambda item: (-item["score"], len(item["term"]), item["term"]))
    selected = ranked[:limit]
    # Preserve semantic candidates even when lexical matches dominate.
    semantic_items = [item for item in ranked if "semantic" in item["methods"]]
    present = sum(1 for item in selected if "semantic" in item["methods"])
    if present < 4:
        for item in semantic_items:
            if item in selected:
                continue
            replace = next(
                (i for i in range(len(selected) - 1, -1, -1)
                 if "semantic" not in selected[i]["methods"]
                 and selected[i]["match_method"] not in {"exact_code", "exact_term", "normalized"}),
                None,
            )
            if replace is None:
                break
            selected[replace] = item
            present += 1
            if present >= 4:
                break
    selected.sort(key=lambda item: (-item["score"], len(item["term"]), item["term"]))
    return selected


def _mapping_specificity(original: str, item: dict[str, Any]) -> str | None:
    from app.meddra.coding import _unsupported_specificity
    return _unsupported_specificity(original, item)
