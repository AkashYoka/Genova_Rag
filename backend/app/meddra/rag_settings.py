"""Persisted RAG-AE settings used by upload, assess, traces, and index map."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from app.meddra import db

DEFAULTS: dict[str, Any] = {
    "document_categories": [
        {"key": "pre_screen_rules_ontology", "label": "Pre-screen rules"},
        {"key": "retrieved_context", "label": "Retrieved context documents"},
    ],
    "document_types": [
        {"key": "sop_ae", "label": "SOP — AE assessment"},
        {"key": "sop_special_situations", "label": "SOP — Special situations"},
        {"key": "prescriber_info", "label": "Prescriber Info"},
        {"key": "sop_pregnancy", "label": "SOP — Pregnancy"},
        {"key": "sop_lactation", "label": "SOP — Lactation"},
        {"key": "causality_ref", "label": "Causality Ref"},
    ],
    "document_scopes": [
        {"key": "common", "label": "common (company-wide)"},
        {"key": "individual", "label": "individual (drug-specific)"},
    ],
    "default_document_category": "retrieved_context",
    "default_document_type": "sop_ae",
    "default_scope": "common",
    "assess_timeout_seconds": 300,
    "trace_timeout_seconds": 30,
    "index_map_timeout_seconds": 30,
    "upload_timeout_seconds": 1200,
    "language": "en",
    "storage_backend": "filesystem",
    "filesystem_directory": "rag_documents",
    "versioning_strategy": "incremental",
    "max_versions_per_document": 10,
    "require_change_summary": True,
    "allowed_extensions": "pdf docx txt md",
    "max_upload_filesize_mb": 50,
    "enable_audit_log": True,
    "batch_status_poll_enabled": True,
    "status_poll_interval_minutes": 1,
    "retrieval_top_k": 8,
    "rerank_enabled": False,
    "table_rag_enabled": True,
    "chunk_strategy": "semantic_llm",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def seed_defaults() -> None:
    for key, value in DEFAULTS.items():
        row = db.query_one("SELECT key FROM app_settings WHERE key = ?", (key,))
        if row:
            continue
        db.execute(
            "INSERT INTO app_settings(key, value_json, updated_at, updated_by) VALUES (?, ?, ?, ?)",
            (key, json.dumps(value), _now(), "system"),
        )


def get_all() -> dict[str, Any]:
    seed_defaults()
    payload = dict(DEFAULTS)
    for row in db.query("SELECT key, value_json FROM app_settings"):
        try:
            payload[row["key"]] = json.loads(row["value_json"])
        except (TypeError, ValueError):
            continue
    payload["storage_backend"] = "filesystem"
    return payload


def get_value(key: str, default: Any = None) -> Any:
    settings = get_all()
    return settings.get(key, DEFAULTS.get(key, default))


def update(values: dict[str, Any], actor: str) -> dict[str, Any]:
    seed_defaults()
    allowed = set(DEFAULTS)
    for key, value in values.items():
        if key not in allowed:
            continue
        if key == "storage_backend":
            value = "filesystem"
        db.execute(
            """
            INSERT INTO app_settings(key, value_json, updated_at, updated_by)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json,
                updated_at = excluded.updated_at, updated_by = excluded.updated_by
            """,
            (key, json.dumps(value), _now(), actor),
        )
    return get_all()


def allowed_extensions() -> set[str]:
    raw = str(get_value("allowed_extensions") or "pdf docx txt md")
    return {item.strip().lower().lstrip(".") for item in raw.replace(",", " ").split() if item.strip()}


def max_upload_bytes() -> int:
    mb = int(get_value("max_upload_filesize_mb") or 50)
    return max(1, mb) * 1024 * 1024
