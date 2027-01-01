"""Unified traces for assessment, mapping, and knowledge indexing."""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from app.meddra import db
from app.meddra import mapping_traces


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TraceRecorder:
    def __init__(self, trace_type: str, user_id: int | None, *, case_id: str | None = None, job_id: str | None = None):
        self.id = str(uuid.uuid4())
        self.trace_type = trace_type
        self.user_id = user_id
        self.case_id = case_id
        self.job_id = job_id
        self.steps: list[dict[str, Any]] = []
        self.debug: dict[str, Any] = {"llm_calls": [], "retrievals": []}
        self.started = time.monotonic()

    def step(self, name: str, status: str = "success", duration_ms: int | None = None, detail: Any = None) -> None:
        self.steps.append({
            "step": name,
            "status": status,
            "duration_ms": duration_ms if duration_ms is not None else 0,
            "detail": detail,
        })

    def timed(self, name: str):
        return _TimedStep(self, name)

    def save(self, summary: dict[str, Any], debug: bool = False) -> str:
        summary = {
            **summary,
            "trace_id": self.id,
            "type": self.trace_type,
            "created_at": _now(),
            "total_duration_ms": round((time.monotonic() - self.started) * 1000),
        }
        db.execute(
            """
            INSERT INTO coding_traces(id, trace_type, user_id, case_id, job_id, summary_json, steps_json, debug_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.id,
                self.trace_type,
                self.user_id,
                self.case_id,
                self.job_id,
                json.dumps(summary),
                json.dumps(self.steps),
                json.dumps(self.debug) if debug else None,
                summary["created_at"],
            ),
        )
        return self.id


class _TimedStep:
    def __init__(self, recorder: TraceRecorder, name: str):
        self.recorder = recorder
        self.name = name
        self.started = 0.0
        self.detail: Any = None

    def __enter__(self):
        self.started = time.monotonic()
        return self

    def __exit__(self, exc_type, exc, tb):
        duration = round((time.monotonic() - self.started) * 1000)
        self.recorder.step(self.name, "failed" if exc else "success", duration, self.detail)
        return False


def get_trace(trace_id: str, user: dict[str, Any]) -> dict[str, Any]:
    row = db.query_one("SELECT * FROM coding_traces WHERE id = ?", (trace_id,))
    if row:
        if user.get("role") != "admin" and row["user_id"] not in (None, user.get("id")):
            raise LookupError("Trace not found")
        return {
            "trace_id": row["id"],
            "trace_type": row["trace_type"],
            "created_at": row["created_at"],
            "summary": json.loads(row["summary_json"] or "{}"),
            "steps": json.loads(row["steps_json"] or "[]"),
            "debug": json.loads(row["debug_json"]) if row["debug_json"] else None,
        }
    mapping = mapping_traces.get_trace(trace_id, None if user.get("role") == "admin" else user.get("id"))
    mapping["trace_type"] = "meddra_mapping"
    return mapping


def list_traces(user: dict[str, Any], q: str = "", trace_type: str = "", limit: int = 50, offset: int = 0) -> dict[str, Any]:
    clauses = ["1=1"]
    params: list[Any] = []
    if user.get("role") != "admin":
        clauses.append("(user_id = ? OR user_id IS NULL)")
        params.append(user.get("id"))
    if trace_type:
        clauses.append("trace_type = ?")
        params.append(trace_type)
    if q:
        clauses.append("(id LIKE ? OR trace_type LIKE ? OR summary_json LIKE ?)")
        like = f"%{q}%"
        params.extend([like, like, like])
    where = " AND ".join(clauses)
    total = db.query_one(f"SELECT COUNT(*) AS n FROM coding_traces WHERE {where}", params)["n"]
    rows = db.query(
        f"SELECT * FROM coding_traces WHERE {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
        [*params, limit, offset],
    )
    items = []
    for row in rows:
        summary = json.loads(row["summary_json"] or "{}")
        items.append({
            "trace_id": row["id"],
            "trace_type": row["trace_type"],
            "created_at": row["created_at"],
            "status": summary.get("status") or "completed",
            "title": summary.get("title") or row["trace_type"],
        })
    mapping_user = user.get("id")
    if user.get("role") == "admin":
        mapping_rows = db.query(
            "SELECT id, status, created_at, source FROM mapping_jobs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        mapping = {
            "total": db.query_one("SELECT COUNT(*) AS n FROM mapping_jobs")["n"],
            "items": [
                {
                    "trace_id": row["id"],
                    "status": row["status"],
                    "created_at": row["created_at"],
                    "source": row["source"],
                    "input_preview": row["source"],
                }
                for row in mapping_rows
                if not q or q.lower() in (row["id"] or "").lower() or q.lower() in (row["source"] or "").lower()
            ],
        }
    else:
        mapping = mapping_traces.list_traces(mapping_user, q=q, status="", limit=limit, offset=0)
    for item in mapping.get("items") or mapping.get("traces") or []:
        if trace_type and trace_type not in {"meddra_mapping", "mapping"}:
            continue
        items.append({
            "trace_id": item.get("trace_id") or item.get("id"),
            "trace_type": "meddra_mapping",
            "created_at": item.get("created_at"),
            "status": item.get("status"),
            "title": item.get("input_preview") or item.get("source") or "MedDRA mapping",
        })
    items.sort(key=lambda item: item.get("created_at") or "", reverse=True)
    return {"total": total + int(mapping.get("total") or 0), "items": items[:limit]}
