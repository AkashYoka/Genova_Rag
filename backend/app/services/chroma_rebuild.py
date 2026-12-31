"""Re-ingest documents after a corrupt Chroma SQLite index is quarantined."""
from __future__ import annotations

import json
import logging
import os

from app.config import get_settings
from app.models import Document
from app.rag.vectordb.vectorstore import chroma_rebuild_needed

logger = logging.getLogger(__name__)
settings = get_settings()

_CLAIMED_STAMP_SUFFIX = ".claimed"


def _stamp_path() -> str:
    from app.rag.vectordb.vectorstore import _rebuild_stamp_path

    return _rebuild_stamp_path()


def _claim_rebuild_stamp() -> str:
    """Atomically claim the rebuild stamp so API and worker do not double-queue."""
    src = _stamp_path()
    claimed = src + _CLAIMED_STAMP_SUFFIX
    try:
        os.rename(src, claimed)
        return claimed
    except FileNotFoundError:
        return ""


def _filepath_for_doc(doc: Document) -> str:
    if getattr(doc, "s3_key", None) or getattr(doc, "storage_backend", None) == "s3":
        return ""
    candidate = os.path.join(
        settings.UPLOAD_DIR, str(doc.user_id), doc.filename or ""
    )
    return candidate if candidate and os.path.exists(candidate) else ""


def requeue_documents_after_chroma_rebuild(*, background_tasks=None) -> int:
    """Queue every live document for ingest if a Chroma rebuild stamp is present.

    Vectors live only in Chroma, so a quarantined sqlite/HNSW tree must be
    rebuilt from the original PDFs. BM25 pickles are left in place.
    """
    claimed_path = _stamp_path() + _CLAIMED_STAMP_SUFFIX
    if chroma_rebuild_needed():
        claimed = _claim_rebuild_stamp()
    elif os.path.exists(claimed_path):
        # Previous requeue crashed after claiming the stamp.
        claimed = claimed_path
    else:
        return 0
    if not claimed:
        return 0

    from app.database import SessionLocal
    from app.services.ingest_control import clear_cancel_for_requeue, empty_checkpoint
    from app.services.ingest_scheduler import enqueue_or_wait

    db = SessionLocal()
    queued = 0
    try:
        docs = (
            db.query(Document)
            .filter(Document.is_deleted.is_(False))
            .order_by(Document.uploaded_at.asc())
            .all()
        )
        for doc in docs:
            status = (doc.status or "").lower()
            if status in {"cancelled"}:
                continue
            clear_cancel_for_requeue(doc)
            doc.status = "pending"
            doc.processing_stage = "queued"
            doc.processing_progress = 0
            doc.error_message = None
            doc.last_error_traceback = None
            doc.chunk_count = 0
            try:
                doc.ingest_checkpoint = json.dumps(empty_checkpoint())
            except Exception:
                pass
            db.commit()
            enqueue_or_wait(
                db=db,
                doc=doc,
                filepath=_filepath_for_doc(doc),
                original_name=doc.original_name,
                user_id=str(doc.user_id),
                background_tasks=background_tasks,
            )
            queued += 1
        try:
            os.remove(claimed)
        except FileNotFoundError:
            pass
        logger.error(
            "Requeued %s documents after corrupt Chroma rebuild",
            queued,
        )
        return queued
    except Exception:
        db.rollback()
        logger.exception("Failed to requeue documents after Chroma rebuild")
        # Put the stamp back so a later startup can retry the requeue.
        try:
            if os.path.exists(claimed) and not chroma_rebuild_needed():
                os.rename(claimed, _stamp_path())
        except Exception:
            pass
        return queued
    finally:
        db.close()


def recover_and_requeue_chroma(*, reason: str = "", background_tasks=None) -> int:
    """Quarantine a corrupt index if needed, then requeue source documents."""
    from app.rag.vectordb.vectorstore import recover_corrupt_chroma_index

    recover_corrupt_chroma_index(reason=reason)
    return requeue_documents_after_chroma_rebuild(background_tasks=background_tasks)
