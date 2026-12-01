"""Bounded concurrent document ingestion scheduler.

Keeps at most ``INGEST_MAX_ACTIVE_PER_USER`` documents in ``processing`` for
each user. Extra uploads stay ``pending`` / ``queued`` until a slot frees.
"""
from __future__ import annotations

import logging
import uuid
from typing import Optional

from app.config import get_settings
from app.models import Document

logger = logging.getLogger(__name__)
settings = get_settings()

QUEUED_WAIT_PREFIX = "queued_wait_"


def max_active_per_user() -> int:
    return max(1, int(getattr(settings, "INGEST_MAX_ACTIVE_PER_USER", 2) or 2))


def count_active_ingests(db, user_id: str) -> int:
    return (
        db.query(Document)
        .filter(
            Document.user_id == user_id,
            Document.is_deleted.is_(False),
            Document.status == "processing",
        )
        .count()
    )


def list_pending_ingest_docs(db, user_id: str, *, limit: int = 5) -> list[Document]:
    return (
        db.query(Document)
        .filter(
            Document.user_id == user_id,
            Document.is_deleted.is_(False),
            Document.cancel_requested.is_(False),
            Document.pause_requested.is_(False),
            Document.status.in_(("pending", "queued")),
        )
        .order_by(Document.uploaded_at.asc())
        .limit(limit)
        .all()
    )


def can_start_ingest(db, user_id: str) -> bool:
    return count_active_ingests(db, user_id) < max_active_per_user()


def mark_waiting_for_slot(doc: Document) -> str:
    """Park a document until a processing slot opens. Returns a wait token id."""
    doc.status = "pending"
    doc.processing_stage = "queued"
    if int(doc.processing_progress or 0) <= 0:
        doc.processing_progress = 0
    task_id = f"{QUEUED_WAIT_PREFIX}{uuid.uuid4().hex}"
    doc.celery_task_id = task_id
    return task_id


def dispatch_ingest(
    *,
    document_id,
    filepath: str,
    original_name: str,
    user_id: str,
    background_tasks=None,
) -> str:
    """Start Celery / BackgroundTasks for one document (slot already reserved)."""
    from app.celery_app import celery_app as _celery
    from app.services.document_ingestion import ingest_document
    from app.services.ingest_control import persist_celery_task_id
    from app.tasks import process_document

    use_local_bg = (
        bool(getattr(_celery.conf, "task_always_eager", False))
        and background_tasks is not None
    )
    if use_local_bg:
        task_id = f"local_{uuid.uuid4().hex}"
        persist_celery_task_id(str(document_id), task_id)
        background_tasks.add_task(
            ingest_document,
            document_id=document_id,
            filepath=filepath,
            original_name=original_name,
            user_id=user_id,
        )
        logger.info(
            "INGEST_SCHEDULER start document_id=%s user_id=%s mode=local task_id=%s",
            document_id,
            user_id,
            task_id,
        )
        return task_id

    try:
        task = process_document.delay(
            document_id=document_id,
            filepath=filepath,
            original_name=original_name,
            user_id=user_id,
        )
        persist_celery_task_id(str(document_id), task.id)
        logger.info(
            "INGEST_SCHEDULER start document_id=%s user_id=%s mode=celery task_id=%s",
            document_id,
            user_id,
            task.id,
        )
        return task.id
    except Exception as exc:
        logger.warning(
            "INGEST_SCHEDULER celery failed document_id=%s: %s — local fallback",
            document_id,
            exc,
        )
        task_id = f"local_{uuid.uuid4().hex}"
        persist_celery_task_id(str(document_id), task_id)
        if background_tasks is not None:
            background_tasks.add_task(
                ingest_document,
                document_id=document_id,
                filepath=filepath,
                original_name=original_name,
                user_id=user_id,
            )
        return task_id


def enqueue_or_wait(
    *,
    db,
    doc: Document,
    filepath: str,
    original_name: str,
    user_id: str,
    background_tasks=None,
) -> str:
    """Start ingest now if under the per-user cap; otherwise wait in queue."""
    if can_start_ingest(db, str(user_id)):
        # Claim the slot optimistically so concurrent uploads serialize.
        doc.status = "pending"
        doc.processing_stage = "queued"
        db.commit()
        return dispatch_ingest(
            document_id=doc.id,
            filepath=filepath,
            original_name=original_name,
            user_id=str(user_id),
            background_tasks=background_tasks,
        )

    task_id = mark_waiting_for_slot(doc)
    db.commit()
    logger.info(
        "INGEST_SCHEDULER wait document_id=%s user_id=%s active=%s max=%s",
        doc.id,
        user_id,
        count_active_ingests(db, str(user_id)),
        max_active_per_user(),
    )
    return task_id


def schedule_next_for_user(
    user_id: str,
    *,
    background_tasks=None,
) -> Optional[str]:
    """Start the oldest waiting document if a slot is free. Returns task id or None."""
    from app.database import SessionLocal

    db = SessionLocal()
    try:
        if not can_start_ingest(db, str(user_id)):
            return None
        pending = list_pending_ingest_docs(db, str(user_id), limit=1)
        if not pending:
            return None
        doc = pending[0]
        filepath = ""
        if getattr(doc, "storage_backend", None) != "s3" and not getattr(doc, "s3_key", None):
            import os

            candidate = os.path.join(settings.UPLOAD_DIR, str(user_id), doc.filename)
            if os.path.exists(candidate):
                filepath = candidate

        task_id = dispatch_ingest(
            document_id=doc.id,
            filepath=filepath,
            original_name=doc.original_name,
            user_id=str(user_id),
            background_tasks=background_tasks,
        )
        db.refresh(doc)
        logger.info(
            "INGEST_SCHEDULER promoted document_id=%s user_id=%s task_id=%s",
            doc.id,
            user_id,
            task_id,
        )
        return task_id
    except Exception as exc:
        logger.warning(
            "INGEST_SCHEDULER promote failed user_id=%s: %s", user_id, exc
        )
        return None
    finally:
        db.close()
