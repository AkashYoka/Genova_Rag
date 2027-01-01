"""Build Genova-style table evidence for case assessment.

Tables are expanded into independent cell facts and ranked by caption token
overlap with the case narrative. No product dosing rules are applied.
"""

from __future__ import annotations

import json
import re
from typing import Any

from app.meddra import db
from app.meddra.independent_rows import (
    _axis_affinity,
    _parallel_value_columns,
    _query_numbers,
    _text_covers_number,
    independent_rows_prompt_block,
)

_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9\-]{2,}")
_STOP = {
    "the", "and", "for", "with", "from", "that", "this", "table", "every",
    "row", "column", "cell", "patient", "patients",
}


def _tokens(text: str) -> set[str]:
    return {tok.lower() for tok in _TOKEN_RE.findall(text or "") if tok.lower() not in _STOP}


def caption_overlap(query: str, caption: str) -> int:
    return len(_tokens(query) & _tokens(caption))


def load_tables_for_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()

    def add(table: dict[str, Any]) -> None:
        key = (
            table.get("document_id"),
            table.get("title") or table.get("caption"),
            table.get("page"),
            json.dumps(table.get("headers") or []),
        )
        if key in seen:
            return
        seen.add(key)
        tables.append(table)

    for hit in hits:
        for table in hit.get("tables") or []:
            add({
                **table,
                "caption": table.get("caption") or table.get("title") or "",
                "document_id": hit.get("document_id"),
                "filename": hit.get("filename"),
            })

    doc_ids = [hit.get("document_id") for hit in hits if hit.get("document_id")]
    if not doc_ids:
        return tables
    placeholders = ",".join("?" for _ in doc_ids)
    rows = db.query(
        f"""
        SELECT t.title, t.page, t.headers_json, t.rows_json, t.document_id, d.filename
        FROM knowledge_tables t
        JOIN knowledge_documents d ON d.id = t.document_id
        WHERE t.document_id IN ({placeholders})
        ORDER BY t.table_index
        """,
        doc_ids,
    )
    for row in rows:
        add({
            "title": row["title"],
            "caption": row["title"] or "",
            "page": row["page"],
            "headers": json.loads(row["headers_json"] or "[]"),
            "rows": json.loads(row["rows_json"] or "[]"),
            "document_id": row["document_id"],
            "filename": row["filename"],
        })
    return tables


def lookup_query(narrative: str, tables: list[dict[str, Any]]) -> str:
    """Keep query numbers that sit on a retrieved table axis; mask the rest."""
    if not (narrative or "").strip() or not tables:
        return narrative
    axes: list[tuple[str, str]] = []
    for table in tables:
        headers = [str(h or "").strip() for h in (table.get("headers") or [])]
        rows = table.get("rows") or []
        if not headers:
            continue
        value_cols = _parallel_value_columns(headers)
        key_cols = [i for i in range(len(headers)) if i not in value_cols] or [0]
        for ci in key_cols:
            label = headers[ci]
            for row in rows:
                cell = str(row[ci] if ci < len(row) else "")
                if cell:
                    axes.append((cell, label))
        for ci in sorted(value_cols):
            axes.append((headers[ci], headers[ci]))
    if not axes:
        return narrative

    keep: set[float] = set()
    for number in _query_numbers(narrative):
        for cover_text, axis_label in axes:
            if _text_covers_number(cover_text, number) and _axis_affinity(number, narrative, axis_label) > 0:
                keep.add(number)
                break
    if not keep:
        return narrative

    def repl(match: re.Match[str]) -> str:
        try:
            value = float(match.group(0))
        except ValueError:
            return match.group(0)
        return match.group(0) if value in keep else "N"

    return re.sub(r"\d+(?:\.\d+)?", repl, narrative)


def rank_tables(narrative: str, tables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ranked = []
    for table in tables:
        caption = str(table.get("caption") or table.get("title") or "")
        ranked.append((caption_overlap(narrative, caption), table))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [table for _score, table in ranked]


def build_table_context(narrative: str, hits: list[dict[str, Any]], *, full_tables: int = 4) -> str:
    tables = rank_tables(narrative, load_tables_for_hits(hits))
    if not tables:
        return ""
    query = lookup_query(narrative, tables)
    blocks: list[str] = []
    for index, table in enumerate(tables):
        payload = {
            "caption": table.get("caption") or table.get("title") or "",
            "page": table.get("page"),
            "headers": table.get("headers") or [],
            "rows": table.get("rows") or [],
        }
        filename = table.get("filename") or ""
        page = table.get("page") or "?"
        source = f"{filename}, Page {page}".strip(", ")
        if index < full_tables:
            block = independent_rows_prompt_block(payload, query=query, include_grid=False)
        else:
            caption = payload["caption"] or "Table"
            block = f"TABLE STUB — {caption} — page {page}\n(Not fully expanded; prefer cell_fact lines from higher-ranked tables.)"
        if source:
            block = f"[{source}]\n{block}"
        blocks.append(block)
    return "\n\n".join(blocks)
