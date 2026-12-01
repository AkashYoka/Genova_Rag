"""Ingest lifecycle control: cancel, pause/resume, checkpoints, Celery bookkeeping.

Workers check cooperative flags between stages and embedding batches. Trash and
cancel never rely on Celery revoke alone.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from app.models import Document

logger = logging.getLogger(__name__)

# ── Status / stage constants ─────────────────────────────────────────────────
STATUS_PENDING = "pending"
STATUS_PROCESSING = "processing"
STATUS_PAUSING = "pausing"
STATUS_PAUSED = "paused"
STATUS_CANCELLED = "cancelled"
STATUS_FAILED = "failed"
STATUS_READY = "ready"

STAGE_CANCELLED = "cancelled"
STAGE_PAUSED = "paused"

ACTIVE_STATUSES = frozenset(
    {STATUS_PENDING, STATUS_PROCESSING, STATUS_PAUSING, "queued"}
)
TERMINAL_STATUSES = frozenset(
    {STATUS_READY, STATUS_FAILED, STATUS_CANCELLED, STATUS_PAUSED}
)

CHECKPOINT_VERSION = 1

# Stages with durable side effects that can be skipped on resume once completed.
DURABLE_STAGES = frozenset(
    {"embed_index", "hierarchy", "enrichment", "completed"}
)


class IngestCancelled(Exception):
    """Raised when an in-flight ingest must stop (trash, cancel, or missing doc)."""

    def __init__(self, reason: str = "cancelled"):
        self.reason = reason
        super().__init__(reason)


class IngestPaused(Exception):
    """Raised when the worker should release after finishing the current unit."""

    def __init__(self, reason: str = "paused"):
        self.reason = reason
        super().__init__(reason)


# ── Checkpoint helpers ───────────────────────────────────────────────────────

def empty_checkpoint() -> dict[str, Any]:
    return {
        "version": CHECKPOINT_VERSION,
        "completed_stages": [],
        "embed_batches_done": 0,
        "embed_batch_size": 50,
        "chunk_count": 0,
        "page_count": 0,
        "updated_at": None,
    }


def load_checkpoint(doc: Document) -> dict[str, Any]:
    raw = getattr(doc, "ingest_checkpoint", None)
    if not raw:
        return empty_checkpoint()
    try:
        data = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except Exception:
        return empty_checkpoint()
    base = empty_checkpoint()
    base.update({k: v for k, v in (data or {}).items() if k in base or k == "version"})
    if not isinstance(base.get("completed_stages"), list):
        base["completed_stages"] = []
    return base


def dump_checkpoint(checkpoint: dict[str, Any]) -> str:
    payload = dict(empty_checkpoint())
    payload.update(checkpoint or {})
    payload["version"] = CHECKPOINT_VERSION
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    return json.dumps(payload, ensure_ascii=False)


def stage_completed(checkpoint: dict[str, Any], stage: str) -> bool:
    return stage in list(checkpoint.get("completed_stages") or [])


def mark_stage_completed(
    checkpoint: dict[str, Any],
    stage: str,
    *,
    page_count: int | None = None,
    chunk_count: int | None = None,
) -> dict[str, Any]:
    completed = list(checkpoint.get("completed_stages") or [])
    if stage not in completed:
        completed.append(stage)
    checkpoint["completed_stages"] = completed
    if page_count is not None:
        checkpoint["page_count"] = int(page_count)
    if chunk_count is not None:
        checkpoint["chunk_count"] = int(chunk_count)
        # New chunk set invalidates prior embed batch progress.
        if stage in ("semantic_chunk", "table_rag", "image_captions"):
            checkpoint["embed_batches_done"] = 0
    return checkpoint


def persist_checkpoint(document_id: str, checkpoint: dict[str, Any]) -> None:
    from app.database import SessionLocal

    db = SessionLocal()
    try:
        doc = db.query(Document).filter(Document.id == document_id).first()
        if not doc:
            return
        doc.ingest_checkpoint = dump_checkpoint(checkpoint)
        db.commit()
    except Exception as exc:
        logger.warning(
            "Failed to persist ingest checkpoint for %s: %s", document_id, exc
        )
    finally:
        db.close()


def should_skip_stage(checkpoint: dict[str, Any], stage: str) -> bool:
    """Skip only durable stages that already completed successfully."""
    return stage in DURABLE_STAGES and stage_completed(checkpoint, stage)


# ── Task id / revoke ─────────────────────────────────────────────────────────

def persist_celery_task_id(document_id: str, task_id: str) -> None:
    """Store the queued Celery / local task id on the document row."""
    from app.database import SessionLocal

    db = SessionLocal()
    try:
        doc = db.query(Document).filter(Document.id == document_id).first()
        if not doc:
            return
        doc.celery_task_id = task_id
        db.commit()
    except Exception as exc:
        logger.warning(
            "Failed to persist celery_task_id for document %s: %s",
            document_id,
            exc,
        )
    finally:
        db.close()


def revoke_celery_task(
    task_id: Optional[str],
    *,
    document_id: Optional[str] = None,
) -> None:
    """Best-effort revoke of a Celery task. Local BackgroundTasks ids are ignored."""
    if not task_id or str(task_id).startswith("local_"):
        return
    try:
        from app.celery_app import celery_app

        celery_app.control.revoke(str(task_id), terminate=False)
        logger.info(
            "Revoked ingest task task_id=%s document_id=%s",
            task_id,
            document_id,
        )
    except Exception as exc:
        logger.warning(
            "Could not revoke ingest task task_id=%s document_id=%s: %s",
            task_id,
            document_id,
            exc,
        )


# ── Cancel / pause requests ──────────────────────────────────────────────────

def request_cancel(
    doc: Document,
    *,
    reason: str = "cancelled",
    revoke: bool = True,
) -> None:
    """Mark a document's ingest as cancelled and optionally revoke Celery.

    Caller must commit the session. Safe to call on already-cancelled docs.
    """
    doc.cancel_requested = True
    doc.pause_requested = False
    if (doc.status or "") in (
        STATUS_PENDING,
        STATUS_PROCESSING,
        STATUS_PAUSING,
        STATUS_PAUSED,
        STATUS_CANCELLED,
        "queued",
    ):
        doc.status = STATUS_CANCELLED
        doc.processing_stage = STAGE_CANCELLED
        doc.error_message = None
    if revoke:
        revoke_celery_task(getattr(doc, "celery_task_id", None), document_id=str(doc.id))


def request_pause(doc: Document) -> None:
    """Ask the worker to pause at the next checkpoint. Caller commits."""
    if (doc.status or "") not in (STATUS_PROCESSING, STATUS_PENDING, "queued", STATUS_PAUSING):
        raise ValueError("Document is not actively ingesting")
    doc.pause_requested = True
    doc.cancel_requested = False
    doc.status = STATUS_PAUSING


def clear_cancel_for_requeue(doc: Document) -> None:
    """Reset cancel/pause flags before retry / re-chunk / reindex / resume."""
    doc.cancel_requested = False
    doc.pause_requested = False
    if (doc.status or "") in (STATUS_CANCELLED, STATUS_PAUSED, STATUS_PAUSING, STATUS_FAILED):
        doc.status = STATUS_PENDING
    doc.processing_stage = "queued"
    doc.processing_progress = 0
    doc.error_message = None
    doc.completed_at = None


def clear_pause_for_resume(doc: Document) -> None:
    """Prepare a paused document to be re-queued without wiping checkpoints."""
    doc.pause_requested = False
    doc.cancel_requested = False
    doc.status = STATUS_PENDING
    if (doc.processing_stage or "") == STAGE_PAUSED:
        # Keep last real stage in checkpoint; show queued until worker starts.
        doc.processing_stage = "queued"
    doc.error_message = None


# ── Worker gates ─────────────────────────────────────────────────────────────

def assert_ingest_allowed(document_id: str) -> None:
    """Raise cancel/pause if the document must not continue processing."""
    from app.database import SessionLocal

    db = SessionLocal()
    try:
        doc = db.query(Document).filter(Document.id == document_id).first()
        if not doc:
            raise IngestCancelled("document_missing")
        if bool(getattr(doc, "is_deleted", False)):
            raise IngestCancelled("trashed")
        if bool(getattr(doc, "cancel_requested", False)):
            raise IngestCancelled("cancel_requested")
        if (doc.status or "") == STATUS_CANCELLED:
            raise IngestCancelled("status_cancelled")
        if bool(getattr(doc, "pause_requested", False)) or (doc.status or "") == STATUS_PAUSING:
            raise IngestPaused("pause_requested")
        if (doc.status or "") == STATUS_PAUSED:
            raise IngestPaused("status_paused")
    finally:
        db.close()


def mark_ingest_aborted(document_id: str, reason: str) -> None:
    """Persist cancelled stage without promoting the document to ready/failed."""
    from app.database import SessionLocal

    db = SessionLocal()
    try:
        doc = db.query(Document).filter(Document.id == document_id).first()
        if not doc:
            return
        if (doc.status or "") == STATUS_READY:
            return
        doc.cancel_requested = True
        doc.pause_requested = False
        if not doc.is_deleted:
            doc.status = STATUS_CANCELLED
        elif (doc.status or "") in ACTIVE_STATUSES | {STATUS_PAUSED, STATUS_PAUSING}:
            doc.status = STATUS_CANCELLED
        doc.processing_stage = STAGE_CANCELLED
        doc.error_message = f"Ingestion stopped: {reason}"[:500]
        db.commit()
        logger.info(
            "Ingest aborted document_id=%s reason=%s is_deleted=%s",
            document_id,
            reason,
            doc.is_deleted,
        )
    except Exception as exc:
        logger.warning(
            "Failed to mark ingest aborted for %s: %s", document_id, exc
        )
    finally:
        db.close()


def mark_ingest_paused(
    document_id: str,
    checkpoint: dict[str, Any],
    *,
    reason: str = "paused",
) -> None:
    """Persist paused status + checkpoint and release the worker slot."""
    from app.database import SessionLocal

    db = SessionLocal()
    try:
        doc = db.query(Document).filter(Document.id == document_id).first()
        if not doc:
            return
        if (doc.status or "") == STATUS_READY:
            return
        if bool(getattr(doc, "cancel_requested", False)) or bool(
            getattr(doc, "is_deleted", False)
        ):
            # Cancel/trash wins over pause.
            return
        doc.pause_requested = False
        doc.status = STATUS_PAUSED
        doc.processing_stage = STAGE_PAUSED
        doc.ingest_checkpoint = dump_checkpoint(checkpoint)
        doc.error_message = None
        db.commit()
        logger.info(
            "Ingest paused document_id=%s reason=%s completed=%s",
            document_id,
            reason,
            checkpoint.get("completed_stages"),
        )
    except Exception as exc:
        logger.warning("Failed to mark ingest paused for %s: %s", document_id, exc)
    finally:
        db.close()
