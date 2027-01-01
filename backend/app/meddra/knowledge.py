"""Knowledge document registry, versioning, audit, preview, and index map."""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.meddra import db
from app.meddra.config import get_settings
from app.meddra.hierarchy import list_releases
from app.meddra.knowledge_ingest import delete_vectors, document_key, index_document
from app.meddra.platform_traces import TraceRecorder
from app.meddra.rag_settings import allowed_extensions, get_value, max_upload_bytes

TYPE_LABELS = {
    "sop_ae": "SOP — AE assessment",
    "sop_special_situations": "SOP — Special situations",
    "prescriber_info": "Prescriber Info",
    "sop_pregnancy": "SOP — Pregnancy",
    "sop_lactation": "SOP — Lactation",
    "causality_ref": "Causality Ref",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def storage_dir() -> Path:
    settings = get_settings()
    folder = str(get_value("filesystem_directory") or "rag_documents")
    path = Path(settings.DATA_DIR) / folder
    path.mkdir(parents=True, exist_ok=True)
    return path


def audit(document_id: str | None, actor: str, action: str, detail: str = "") -> None:
    if not get_value("enable_audit_log"):
        return
    db.execute(
        "INSERT INTO knowledge_audit(document_id, actor, action, detail, created_at) VALUES (?, ?, ?, ?, ?)",
        (document_id, actor, action, detail, _now()),
    )


def _doc(row: Any) -> dict[str, Any]:
    item = dict(row)
    item["type_label"] = TYPE_LABELS.get(item.get("doc_type"), item.get("doc_type"))
    item["indexed"] = item.get("indexed_status") == "indexed"
    return item


def meddra_corpus() -> list[dict[str, Any]]:
    items = []
    for release in list_releases():
        counts = {}
        try:
            counts = json.loads(release.get("record_counts") or "{}")
        except (TypeError, ValueError):
            counts = {}
        chunk_row = db.query_one("SELECT COUNT(*) AS n FROM chunks WHERE release_id = ?", (release["id"],))
        items.append({
            "id": f"meddra-{release['id']}",
            "corpus_kind": "meddra",
            "filename": f"MedDRA {release['version']} {release['language']}",
            "document_key": f"meddra_{release['version']}_{release['language']}".lower(),
            "category": "terminology",
            "doc_type": "meddra",
            "type_label": "MedDRA dictionary",
            "company": "",
            "drug": "all",
            "scope": "common",
            "version_label": release["version"],
            "version_number": release["id"],
            "status": "completed" if release["status"] == "ready" else release["status"],
            "indexed_status": "indexed" if release.get("is_active") else "not_indexed",
            "chunk_count": int(chunk_row["n"] if chunk_row else 0),
            "chunk_card_count": int(counts.get("llt") or 0),
            "link_count": 0,
            "page_count": 0,
            "active": bool(release.get("is_active")),
            "uploaded_by": "system",
            "created_at": release.get("imported_at"),
            "updated_at": release.get("imported_at"),
            "chunk_strategy": "hierarchy",
        })
    return items


def list_documents(query: str = "") -> dict[str, Any]:
    rows = db.query(
        """
        SELECT d.* FROM knowledge_documents d
        JOIN (
            SELECT document_key, MAX(version_number) AS version_number
            FROM knowledge_documents GROUP BY document_key
        ) latest ON latest.document_key = d.document_key AND latest.version_number = d.version_number
        ORDER BY d.updated_at DESC
        """
    )
    items = [_doc(row) for row in rows]
    if query:
        needle = query.lower()
        items = [
            item for item in items
            if needle in " ".join([
                item.get("filename") or "", item.get("doc_type") or "", item.get("company") or "",
                item.get("drug") or "", item.get("scope") or "", item.get("document_key") or "",
            ]).lower()
        ]
    return {
        "items": items,
        "total": len(items),
        "terminology": meddra_corpus(),
        "defaults": {
            "category": get_value("default_document_category"),
            "doc_type": get_value("default_document_type"),
            "scope": get_value("default_scope"),
            "drug": "all",
            "company": "",
        },
        "vocab": {
            "categories": get_value("document_categories"),
            "types": get_value("document_types"),
            "scopes": get_value("document_scopes"),
        },
    }


def get_document(document_id: str) -> dict[str, Any]:
    row = db.query_one("SELECT * FROM knowledge_documents WHERE id = ?", (document_id,))
    if not row:
        raise LookupError("Document not found")
    return _doc(row)


def versions(document_id: str) -> list[dict[str, Any]]:
    doc = get_document(document_id)
    rows = db.query(
        "SELECT * FROM knowledge_documents WHERE document_key = ? ORDER BY version_number DESC",
        (doc["document_key"],),
    )
    return [_doc(row) for row in rows]


def audit_log(document_id: str) -> list[dict[str, Any]]:
    get_document(document_id)
    return [dict(row) for row in db.query(
        "SELECT * FROM knowledge_audit WHERE document_id = ? ORDER BY id DESC",
        (document_id,),
    )]


def preview(document_id: str) -> dict[str, Any]:
    doc = get_document(document_id)
    chunks = [dict(row) for row in db.query(
        "SELECT chunk_index, text, page, section_title, part_type FROM knowledge_chunks WHERE document_id = ? ORDER BY chunk_index LIMIT 40",
        (document_id,),
    )]
    return {"document": doc, "chunks": chunks}


def index_map(document_id: str, query: str = "") -> dict[str, Any]:
    doc = get_document(document_id)
    parts = []
    for row in db.query("SELECT * FROM knowledge_parts WHERE document_id = ? ORDER BY part_number", (document_id,)):
        part = dict(row)
        part["refers_to"] = json.loads(part.pop("refers_to_json") or "[]")
        part["referred_from"] = json.loads(part.pop("referred_from_json") or "[]")
        part["tables"] = json.loads(part.pop("tables_json") or "[]")
        part["meddra_terms"] = json.loads(part.pop("meddra_json") or "[]")
        parts.append(part)
    tables = []
    for row in db.query("SELECT * FROM knowledge_tables WHERE document_id = ? ORDER BY table_index", (document_id,)):
        tables.append({
            "id": row["id"],
            "table_index": row["table_index"],
            "title": row["title"],
            "page": row["page"],
            "headers": json.loads(row["headers_json"] or "[]"),
            "rows": json.loads(row["rows_json"] or "[]"),
        })
    meddra = []
    seen = set()
    for part in parts:
        for term in part.get("meddra_terms") or []:
            key = (term.get("code"), term.get("term"))
            if key not in seen:
                seen.add(key)
                meddra.append(term)
    if query:
        needle = query.lower()
        parts = [part for part in parts if needle in (part.get("title") or "").lower() or needle in (part.get("text") or "").lower()]
        tables = [table for table in tables if needle in (table.get("title") or "").lower() or needle in json.dumps(table).lower()]
        meddra = [term for term in meddra if needle in (term.get("term") or "").lower() or needle in (term.get("code") or "")]
    return {"document": doc, "parts": parts, "tables": tables, "meddra_terms": meddra}


def _next_version(key: str) -> tuple[int, str]:
    row = db.query_one(
        "SELECT MAX(version_number) AS n FROM knowledge_documents WHERE document_key = ?",
        (key,),
    )
    number = int(row["n"] or 0) + 1
    strategy = get_value("versioning_strategy") or "incremental"
    label = f"1.0.{number}" if strategy == "semantic" else f"v{number}"
    return number, label


def save_upload(
    *,
    filename: str,
    data: bytes,
    category: str,
    doc_type: str,
    company: str,
    drug: str,
    scope: str,
    change_summary: str,
    actor: str,
    user_id: int | None,
) -> dict[str, Any]:
    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix not in allowed_extensions():
        raise ValueError(f"File type .{suffix} is not allowed")
    if len(data) > max_upload_bytes():
        raise ValueError("File exceeds the maximum upload size")
    key = document_key(category, doc_type, company, drug, scope)
    version_number, version_label = _next_version(key)
    max_versions = int(get_value("max_versions_per_document") or 10)
    if version_number > 1 and get_value("require_change_summary") and not (change_summary or "").strip():
        raise ValueError("Change summary is required when uploading a new version")
    document_id = str(uuid.uuid4())
    batch_id = uuid.uuid4().hex[:24]
    stored = storage_dir() / f"{document_id}_{Path(filename).name}"
    stored.write_bytes(data)
    now = _now()
    db.execute(
        """
        INSERT INTO knowledge_documents(
            id, document_key, filename, stored_path, category, doc_type, company, drug, scope,
            version_label, version_number, status, indexed_status, active, chunk_count, chunk_card_count,
            link_count, page_count, batch_request_id, change_summary, uploaded_by, corpus_kind, content_type,
            created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', 'not_indexed', 1, 0, 0, 0, 0, ?, ?, ?, 'document', ?, ?, ?)
        """,
        (
            document_id, key, Path(filename).name, str(stored), category, doc_type, company or "",
            drug or "all", scope, version_label, version_number, batch_id, change_summary or "",
            actor, suffix, now, now,
        ),
    )
    db.execute("UPDATE knowledge_documents SET active = 0 WHERE document_key = ? AND id != ?", (key, document_id))
    audit(document_id, actor, "upload", Path(filename).name)
    if max_versions > 0:
        extras = db.query(
            "SELECT id, stored_path FROM knowledge_documents WHERE document_key = ? ORDER BY version_number DESC",
            (key,),
        )
        for extra in extras[max_versions:]:
            _purge(extra["id"], extra["stored_path"])
    result = reindex(document_id, actor=actor, user_id=user_id)
    return result


def reindex(document_id: str, *, actor: str, user_id: int | None) -> dict[str, Any]:
    doc = get_document(document_id)
    db.execute(
        "UPDATE knowledge_documents SET status = 'indexing', indexed_status = 'not_indexed', updated_at = ? WHERE id = ?",
        (_now(), document_id),
    )
    recorder = TraceRecorder("knowledge_index", user_id, job_id=document_id)
    try:
        with recorder.timed("Genova RAG extract and chunk"):
            stats = index_document(document_id)
        recorder.debug["index"] = stats
        trace_id = recorder.save({
            "status": "completed",
            "title": f"Index {doc['filename']}",
            "document_id": document_id,
            **stats,
        })
        audit(document_id, actor, "indexed", f"chunks={stats['chunk_count']} cards={stats['chunk_card_count']}")
        payload = get_document(document_id)
        payload["trace_id"] = trace_id
        payload["index"] = stats
        return payload
    except Exception as exc:
        db.execute(
            "UPDATE knowledge_documents SET status = 'failed', error_text = ?, updated_at = ? WHERE id = ?",
            (str(exc), _now(), document_id),
        )
        recorder.step("Index failed", "failed", 0, str(exc))
        recorder.save({"status": "failed", "title": f"Index {doc['filename']}", "error": str(exc)})
        audit(document_id, actor, "index_failed", str(exc))
        raise


def delete_document(document_id: str, actor: str) -> None:
    doc = get_document(document_id)
    _purge(document_id, doc["stored_path"])
    audit(document_id, actor, "delete", doc["filename"])


def _purge(document_id: str, stored_path: str) -> None:
    delete_vectors(document_id)
    db.execute("DELETE FROM knowledge_chunks WHERE document_id = ?", (document_id,))
    db.execute("DELETE FROM knowledge_parts WHERE document_id = ?", (document_id,))
    db.execute("DELETE FROM knowledge_tables WHERE document_id = ?", (document_id,))
    db.execute("DELETE FROM knowledge_fts WHERE document_id = ?", (document_id,))
    db.execute("DELETE FROM knowledge_documents WHERE id = ?", (document_id,))
    path = Path(stored_path)
    if path.exists():
        path.unlink()
