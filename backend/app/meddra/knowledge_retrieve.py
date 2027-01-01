"""Hybrid knowledge retrieval: FTS + Chroma, with table boosts for dosing questions."""

from __future__ import annotations

import json
import re
from typing import Any

from app.meddra import db
from app.meddra.embeddings import Embedder
from app.meddra.knowledge_ingest import _chroma
from app.meddra.rag_settings import get_value

DOSING_RE = re.compile(r"\b(dose|dosing|mg|ige|weight|kg|every\s+\d|frequency|table)\b", re.IGNORECASE)


def retrieve(query: str, *, document_ids: list[str] | None = None, drug: str | None = None, top_k: int | None = None) -> list[dict[str, Any]]:
    top_k = int(top_k or get_value("retrieval_top_k") or 8)
    lexical = _fts(query, document_ids=document_ids, limit=max(top_k * 3, 12))
    semantic = _vector(query, document_ids=document_ids, drug=drug, limit=max(top_k * 3, 12))
    merged = _rrf(lexical, semantic)
    if get_value("table_rag_enabled") and DOSING_RE.search(query or ""):
        for item in merged:
            if item.get("part_type") in {"table", "dosing_table"} or item.get("chunk_type") == "table":
                item["score"] = float(item.get("score") or 0) + 0.15
        merged.sort(key=lambda item: item.get("score") or 0, reverse=True)
    hydrated = [_hydrate(item) for item in merged[:top_k]]
    return hydrated


def _active_ids() -> list[str]:
    rows = db.query(
        """
        SELECT id FROM knowledge_documents
        WHERE active = 1 AND indexed_status = 'indexed' AND corpus_kind = 'document'
        """
    )
    return [row["id"] for row in rows]


def _fts(query: str, *, document_ids: list[str] | None, limit: int) -> list[dict[str, Any]]:
    tokens = [tok for tok in re.findall(r"[A-Za-z0-9]+", query or "") if len(tok) > 2][:12]
    if not tokens:
        return []
    match = " OR ".join(tokens)
    ids = document_ids or _active_ids()
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    try:
        rows = db.query(
            f"""
            SELECT c.*, d.filename, d.drug, d.doc_type, d.document_key
            FROM knowledge_fts f
            JOIN knowledge_chunks c ON c.id = f.chunk_id
            JOIN knowledge_documents d ON d.id = c.document_id
            WHERE knowledge_fts MATCH ? AND f.document_id IN ({placeholders})
            LIMIT ?
            """,
            [match, *ids, limit],
        )
    except Exception:
        rows = db.query(
            f"""
            SELECT c.*, d.filename, d.drug, d.doc_type, d.document_key
            FROM knowledge_chunks c
            JOIN knowledge_documents d ON d.id = c.document_id
            WHERE c.document_id IN ({placeholders}) AND c.text LIKE ?
            LIMIT ?
            """,
            [*ids, f"%{tokens[0]}%", limit],
        )
    results = []
    for rank, row in enumerate(rows, start=1):
        item = dict(row)
        item["score"] = 1.0 / rank
        item["source"] = "fts"
        results.append(item)
    return results


def _vector(query: str, *, document_ids: list[str] | None, drug: str | None, limit: int) -> list[dict[str, Any]]:
    ids = document_ids or _active_ids()
    if not ids:
        return []
    try:
        collection = _chroma()
        embedding = Embedder().embed_query(query)
        where: dict[str, Any]
        if len(ids) == 1:
            where = {"document_id": ids[0]}
        else:
            where = {"document_id": {"$in": ids}}
        payload = collection.query(query_embeddings=[embedding], n_results=min(limit, 20), where=where)
    except Exception:
        return []
    results = []
    if not payload or not payload.get("ids"):
        return results
    for rank, chunk_id in enumerate(payload["ids"][0], start=1):
        row = db.query_one(
            """
            SELECT c.*, d.filename, d.drug, d.doc_type, d.document_key
            FROM knowledge_chunks c JOIN knowledge_documents d ON d.id = c.document_id
            WHERE c.id = ?
            """,
            (chunk_id,),
        )
        if not row:
            continue
        if drug and drug.lower() not in {"", "all"} and (row["drug"] or "").lower() not in {drug.lower(), "all"}:
            continue
        distance = (payload.get("distances") or [[1]])[0][rank - 1]
        item = dict(row)
        item["score"] = 1.0 / (1.0 + float(distance or 0))
        item["source"] = "vector"
        results.append(item)
    return results


def _rrf(lexical: list[dict[str, Any]], semantic: list[dict[str, Any]], k: int = 60) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}
    for rank, item in enumerate(lexical, start=1):
        scores[item["id"]] = scores.get(item["id"], 0) + 1.0 / (k + rank)
        items[item["id"]] = item
    for rank, item in enumerate(semantic, start=1):
        scores[item["id"]] = scores.get(item["id"], 0) + 1.0 / (k + rank)
        items[item["id"]] = {**items.get(item["id"], {}), **item}
    ranked = sorted(scores, key=lambda key: scores[key], reverse=True)
    merged = []
    for key in ranked:
        item = items[key]
        item["score"] = scores[key]
        merged.append(item)
    return merged


def _hydrate(item: dict[str, Any]) -> dict[str, Any]:
    meta = {}
    try:
        meta = json.loads(item.get("metadata_json") or "{}")
    except (TypeError, ValueError):
        meta = {}
    tables = []
    if get_value("table_rag_enabled") and (item.get("part_type") in {"table", "dosing_table"} or meta.get("chunk_type") == "table"):
        rows = db.query(
            "SELECT title, page, headers_json, rows_json FROM knowledge_tables WHERE document_id = ? AND page = ?",
            (item["document_id"], item.get("page") or 1),
        )
        for row in rows:
            tables.append({
                "title": row["title"],
                "page": row["page"],
                "headers": json.loads(row["headers_json"] or "[]"),
                "rows": json.loads(row["rows_json"] or "[]")[:20],
            })
    return {
        "chunk_id": item["id"],
        "document_id": item["document_id"],
        "filename": item.get("filename"),
        "page": item.get("page"),
        "page_end": item.get("page_end"),
        "section_title": item.get("section_title"),
        "part_type": item.get("part_type"),
        "text": item.get("text"),
        "score": item.get("score"),
        "drug": item.get("drug"),
        "doc_type": item.get("doc_type"),
        "tables": tables,
        "citation": f"{item.get('filename')}, Page {item.get('page') or '?'}",
    }
