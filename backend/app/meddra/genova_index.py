"""Index knowledge PDFs with the in-process Genova RAG chunking pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "to_dict"):
        return _jsonable(value.to_dict())
    return str(value)


def _flatten_hierarchy(nodes: list[Any]) -> list[dict[str, Any]]:
    from app.rag.chunking.semantic.hierarchy import flatten_sections

    flat = flatten_sections(nodes or [])
    out = []
    for node in flat:
        payload = node.to_dict(include_children=False) if hasattr(node, "to_dict") else dict(node)
        out.append(_jsonable(payload))
    return out


def run_genova_document_index(filepath: str, document_id: str, document_name: str) -> dict[str, Any]:
    from app.rag.chunking.chunker import chunk_document, get_page_count
    from app.rag.chunking.semantic.service import (
        semantic_chunk_document,
        should_use_semantic_chunking,
    )
    from app.rag.ingestion.pdf_layout.parser import parse_pdf
    from app.rag.table_rag.indexing import expand_table_rag_chunks

    path = Path(filepath)
    parsed = None
    page_count = 0
    layout_report: dict[str, Any] = {}
    if path.suffix.lower() == ".pdf":
        parsed = parse_pdf(
            str(path),
            document_id=document_id,
            document_name=document_name,
        )
        page_count = int(getattr(parsed, "page_count", 0) or 0)
        layout_report = dict(getattr(parsed, "report", None) or {})
        if should_use_semantic_chunking(str(path)):
            chunks = semantic_chunk_document(
                str(path),
                document_id=document_id,
                document_name=document_name,
                parsed=parsed,
            )
        else:
            chunks = chunk_document(str(path), document_id=document_id, document_name=document_name)
    else:
        chunks = chunk_document(str(path), document_id=document_id, document_name=document_name)
        try:
            page_count = int(get_page_count(str(path)) or 0)
        except Exception:
            page_count = 1

    hierarchy = list(getattr(chunks, "hierarchy", None) or [])
    report = dict(getattr(chunks, "report", None) or {})
    strategy = str(getattr(chunks, "strategy", None) or "semantic_llm")
    index_version = str(getattr(chunks, "index_version", None) or "")
    page_count = int(getattr(chunks, "page_count", 0) or page_count or 0)

    chunk_list = [dict(item) for item in list(chunks or [])]
    expanded, tables = expand_table_rag_chunks(
        chunk_list,
        document_id=document_id,
        filename=document_name,
        index_version=index_version,
        enabled=True,
    )
    if layout_report:
        report.setdefault("layout_extract", {
            "table_engine": layout_report.get("table_engine"),
            "table_extraction": layout_report.get("table_extraction"),
            "elapsed_s": layout_report.get("elapsed_s"),
        })
    payload = {
        "page_count": page_count or 1,
        "chunks": _jsonable(expanded),
        "hierarchy": _flatten_hierarchy(hierarchy),
        "tables": _jsonable(tables),
        "report": _jsonable(report),
        "strategy": strategy,
        "index_version": index_version,
        "chunk_count": len(expanded),
        "table_count": len(tables),
        "section_count": len(hierarchy) if hierarchy else len(_flatten_hierarchy(hierarchy)),
    }
    logger.info(
        "Genova RAG index done document_id=%s pages=%s chunks=%s tables=%s strategy=%s",
        document_id,
        payload.get("page_count"),
        payload.get("chunk_count"),
        payload.get("table_count"),
        payload.get("strategy"),
    )
    return payload
