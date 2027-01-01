"""Background execution and persistence for mapping jobs."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

from app.meddra import db
from app.meddra.config import get_settings
from app.meddra.logging_setup import request_id_var
from app.meddra.mapping import Pipeline, STAGES, now
from app.meddra.mapping_runtime import Control, MappingCancelled, MappingError, current_control

logger = logging.getLogger(__name__)
_lock = threading.RLock()
_executor: ThreadPoolExecutor | None = None
_controls: dict[str, Control] = {}
TERMINAL = {"completed", "failed", "cancelled"}


def _pool() -> ThreadPoolExecutor:
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(
            max_workers=get_settings().MAPPING_WORKERS,
            thread_name_prefix="meddra-mapping",
        )
    return _executor


def recover_interrupted() -> None:
    """Mark jobs left behind by a previous server process as interrupted."""
    rows = db.query("SELECT id, stages_json FROM mapping_jobs WHERE status IN ('queued','running')")
    for row in rows:
        stages = json.loads(row["stages_json"])
        for stage in stages:
            if stage["status"] == "running":
                stage["status"] = "failed"
                stage["error"] = "The server restarted during mapping."
        db.execute(
            "UPDATE mapping_jobs SET status='failed', stages_json=?, error_json=?, updated_at=? WHERE id=?",
            (json.dumps(stages), json.dumps({
                "code": "interrupted",
                "message": "The server restarted before mapping finished. Retry the mapping.",
                "retryable": True,
            }), now(), row["id"]),
        )


def submit(sources: list[dict[str, Any]], user_id: int | None, request_id: str,
           use_ai: bool = True, debug: bool = False, source: str = "text",
           filename: str | None = None) -> dict[str, Any]:
    settings = get_settings()
    job_id = uuid.uuid4().hex
    timeout = settings.MAPPING_EXCEL_TIMEOUT_SECONDS if source == "excel" else settings.MAPPING_JOB_TIMEOUT_SECONDS
    ctl = Control(job_id, timeout, debug=debug, capture=True)
    stages = [
        {"key": key, "label": label, "status": "pending", "duration_ms": None, "message": "", "error": None}
        for key, label in STAGES
    ]
    payload = {"sources": sources, "use_ai": use_ai, "debug": debug, "filename": filename}
    with _lock:
        if len(_controls) >= 20:
            raise MappingError("Too many mapping jobs are queued. Wait for an existing job to finish.", "busy", True)
        timestamp = now()
        db.execute(
            """INSERT INTO mapping_jobs
               (id,user_id,request_id,source,status,input_json,stages_json,created_at,updated_at)
               VALUES (?,?,?,?,'queued',?,?,?,?)""",
            (job_id, user_id, request_id, source, json.dumps(payload), json.dumps(stages), timestamp, timestamp),
        )
        _controls[job_id] = ctl
        try:
            _pool().submit(_run, job_id, user_id, request_id, source, payload, stages, ctl)
        except Exception:
            _controls.pop(job_id, None)
            db.execute(
                "UPDATE mapping_jobs SET status='failed', error_json=?, updated_at=? WHERE id=?",
                (json.dumps({"code": "unavailable", "message": "Could not start mapping.", "retryable": True}),
                 now(), job_id),
            )
            raise
    return get_job(job_id, user_id)


def _run(job_id, user_id, request_id, source, payload, stages, ctl: Control) -> None:
    request_token = request_id_var.set(request_id)
    control_token = current_control.set(ctl)
    started = time.monotonic()
    by_key = {stage["key"]: stage for stage in stages}

    def snapshot():
        with ctl.lock:
            recorded_events = list(ctl.events)
        return {
            "trace_id": job_id,
            "request_id": request_id,
            "duration_ms": round((time.monotonic() - started) * 1000, 1),
            "stages": stages,
            "events": recorded_events,
            "error": None,
        }

    def save_stages():
        if ctl.capture:
            db.execute(
                "UPDATE mapping_jobs SET stages_json=?, debug_json=?, updated_at=? WHERE id=?",
                (json.dumps(stages), json.dumps(snapshot()), now(), job_id),
            )
        else:
            db.execute(
                "UPDATE mapping_jobs SET stages_json=?, updated_at=? WHERE id=?",
                (json.dumps(stages), now(), job_id),
            )

    @contextmanager
    def stage(key: str):
        ctl.check()
        item = by_key[key]
        ctl.stage = key
        begin = time.monotonic()
        item["status"] = "running"
        item["started_at"] = now()
        save_stages()
        try:
            yield item
        except BaseException as exc:
            item["duration_ms"] = round((time.monotonic() - begin) * 1000, 1)
            if isinstance(exc, MappingCancelled):
                item["status"] = "cancelled"
            else:
                item["status"] = "failed"
                item["error"] = str(exc) if isinstance(exc, MappingError) else "Unexpected error during this stage."
            save_stages()
            raise
        else:
            item["duration_ms"] = round((time.monotonic() - begin) * 1000, 1)
            item["status"] = "completed"
            save_stages()
            logger.info("mapping.stage trace=%s stage=%s duration_ms=%s", job_id, key, item["duration_ms"])

    status = "failed"
    result = None
    error = None
    try:
        with _lock:
            ctl.check()
            # Queue time should not consume the execution budget.
            settings = get_settings()
            timeout = settings.MAPPING_EXCEL_TIMEOUT_SECONDS if source == "excel" else settings.MAPPING_JOB_TIMEOUT_SECONDS
            ctl.deadline = time.monotonic() + timeout
            db.execute("UPDATE mapping_jobs SET status='running', updated_at=? WHERE id=?", (now(), job_id))
        result = Pipeline(stage).run(payload["sources"], payload["use_ai"], user_id, source)
        if payload.get("filename"):
            result["filename"] = payload["filename"]
        status = "completed"
    except MappingCancelled:
        status = "cancelled"
        error = {"code": "cancelled", "message": "Mapping was cancelled.", "retryable": True}
    except MappingError as exc:
        error = {"code": exc.code, "message": str(exc), "retryable": exc.retryable or exc.code == "invalid_response"}
    except Exception:
        logger.exception("mapping.failed trace=%s", job_id)
        error = {"code": "internal_error", "message": "Mapping failed because of an unexpected server error.", "retryable": True}
    finally:
        try:
            with _lock:
                if ctl.cancelled.is_set() and status != "completed":
                    status = "cancelled"
                debug = None
                if ctl.capture:
                    with ctl.lock:
                        recorded_events = list(ctl.events)
                    debug = {
                        "trace_id": job_id,
                        "request_id": request_id,
                        "duration_ms": round((time.monotonic() - started) * 1000, 1),
                        "stages": stages,
                        "events": recorded_events,
                        "error": error,
                    }
                db.execute(
                    """UPDATE mapping_jobs SET status=?, stages_json=?, result_json=?, error_json=?,
                       debug_json=?, updated_at=? WHERE id=?""",
                    (status, json.dumps(stages), json.dumps(result) if result is not None else None,
                     json.dumps(error) if error else None, json.dumps(debug) if debug else None, now(), job_id),
                )
                _controls.pop(job_id, None)
            logger.info("mapping.finished trace=%s status=%s", job_id, status)
        finally:
            current_control.reset(control_token)
            request_id_var.reset(request_token)


def get_job(job_id: str, user_id: int | None, include_result: bool = True) -> dict[str, Any]:
    columns = (
        "id,user_id,request_id,source,status,stages_json,error_json,created_at,updated_at,"
        "json_extract(input_json, '$.debug') AS debug_enabled"
    )
    if include_result:
        columns += ",result_json"
    row = db.query_one(f"SELECT {columns} FROM mapping_jobs WHERE id=?", (job_id,))
    if not row or row["user_id"] != user_id:
        raise LookupError("Mapping job not found")
    data = {
        "id": row["id"],
        "trace_id": row["id"],
        "request_id": row["request_id"],
        "source": row["source"],
        "status": row["status"],
        "debug_enabled": bool(row["debug_enabled"]),
        "stages": json.loads(row["stages_json"]),
        "error": json.loads(row["error_json"]) if row["error_json"] else None,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
    if include_result:
        data["result"] = json.loads(row["result_json"]) if row["result_json"] else None
    return data


def cancel(job_id: str, user_id: int | None) -> dict[str, Any]:
    with _lock:
        job = get_job(job_id, user_id, include_result=False)
        if job["status"] not in TERMINAL:
            ctl = _controls.get(job_id)
            if ctl:
                ctl.cancelled.set()
                if job["status"] == "queued":
                    db.execute(
                        "UPDATE mapping_jobs SET status='cancelled', error_json=?, updated_at=? WHERE id=?",
                        (json.dumps({"code": "cancelled", "message": "Mapping was cancelled.", "retryable": True}),
                         now(), job_id),
                    )
    return get_job(job_id, user_id)


def retry(job_id: str, user_id: int | None, request_id: str) -> dict[str, Any]:
    job = get_job(job_id, user_id, include_result=False)
    if job["status"] not in {"failed", "cancelled"}:
        raise MappingError("Only failed or cancelled mappings can be retried.", "invalid_input")
    row = db.query_one("SELECT input_json FROM mapping_jobs WHERE id=?", (job_id,))
    payload = json.loads(row["input_json"])
    return submit(
        payload["sources"], user_id, request_id,
        use_ai=payload["use_ai"], debug=payload["debug"],
        source=job["source"], filename=payload.get("filename"),
    )


def debug_trace(job_id: str, user_id: int | None) -> dict[str, Any]:
    job = get_job(job_id, user_id, include_result=False)
    row = db.query_one("SELECT input_json, debug_json FROM mapping_jobs WHERE id=?", (job_id,))
    if not json.loads(row["input_json"]).get("debug"):
        raise LookupError("Debug tracing was not enabled for this mapping.")
    ctl = _controls.get(job_id)
    if row["debug_json"] and (job["status"] in TERMINAL or not ctl):
        return json.loads(row["debug_json"])
    events = []
    if ctl:
        with ctl.lock:
            events = list(ctl.events)
    return {"trace_id": job_id, "request_id": job["request_id"], "stages": job["stages"], "events": events}
