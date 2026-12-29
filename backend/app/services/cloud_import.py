"""Import selected cloud PDFs into the existing RAG ingestion pipeline."""
from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import (
    DOCUMENT_SOURCE_DRIVE,
    DOCUMENT_SOURCE_DROPBOX,
    DOCUMENT_SOURCE_DROPBOX_LINK,
    DOCUMENT_SOURCE_ONEDRIVE,
    DOCUMENT_SOURCE_ONEDRIVE_LINK,
    LIFECYCLE_ACTIVE,
    LIFECYCLE_USER_DELETED,
    Document,
    DriveConnection,
    DropboxConnection,
    DropboxDocumentTombstone,
    OneDriveConnection,
    User,
)
from app.services.cloud_providers import CloudProviderError, get_provider
from app.services.document_ingestion import ingest_document

logger = logging.getLogger(__name__)
settings = get_settings()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def looks_like_pdf(data: bytes) -> bool:
    if not data:
        return False
    return data.lstrip()[:4] == b"%PDF"


def _prepare_working_copy(user_id: str, data: bytes) -> tuple[str, str]:
    user_dir = os.path.join(settings.UPLOAD_DIR, str(user_id))
    os.makedirs(user_dir, exist_ok=True)
    stored_filename = f"{uuid.uuid4().hex}.pdf"
    filepath = os.path.join(user_dir, stored_filename)
    with open(filepath, "wb") as handle:
        handle.write(data)
    return stored_filename, filepath


def _mirror_to_s3(user_id: str, stored_filename: str, filepath: str) -> None:
    try:
        from app.services import s3_storage

        if s3_storage.is_configured():
            s3_storage.upload_pdf(str(user_id), stored_filename, filepath)
    except Exception as exc:
        logger.warning("Cloud PDF S3 mirror failed for %s: %s", stored_filename, exc)


def _enqueue(
    document: Document,
    filepath: str,
    background_tasks=None,
    db: Optional[Session] = None,
) -> None:
    """Queue cloud ingest the same way uploads do (eager → BackgroundTasks)."""
    from app.database import SessionLocal
    from app.services.ingest_scheduler import enqueue_or_wait

    owns_session = db is None
    session = db or SessionLocal()
    try:
        # Re-load in this session so enqueue_or_wait can update celery_task_id.
        doc = session.query(Document).filter(Document.id == document.id).first()
        if not doc:
            logger.error("Cannot queue cloud ingest; document %s missing", document.id)
            return
        enqueue_or_wait(
            db=session,
            doc=doc,
            filepath=filepath,
            original_name=doc.original_name,
            user_id=str(doc.user_id),
            background_tasks=background_tasks,
        )
    except Exception as exc:
        logger.warning(
            "Cloud enqueue failed for document %s (%s); ingesting inline",
            document.id,
            exc,
        )
        ingest_document(
            document_id=str(document.id),
            filepath=filepath,
            original_name=document.original_name,
            user_id=str(document.user_id),
        )
    finally:
        if owns_session:
            session.close()


def _find_existing(
    db: Session,
    user: User,
    provider: str,
    file_id: str,
) -> Optional[Document]:
    if provider == "drive":
        return (
            db.query(Document)
            .filter(Document.user_id == user.id, Document.drive_file_id == file_id)
            .first()
        )
    source_types = (
        (DOCUMENT_SOURCE_DROPBOX, DOCUMENT_SOURCE_DROPBOX_LINK)
        if provider == "dropbox"
        else (DOCUMENT_SOURCE_ONEDRIVE, DOCUMENT_SOURCE_ONEDRIVE_LINK)
    )
    return (
        db.query(Document)
        .filter(
            Document.user_id == user.id,
            Document.external_file_id == file_id,
            Document.source_type.in_(source_types),
        )
        .first()
    )


def _remember_source(
    db: Session,
    user: User,
    *,
    provider: str,
    access_mode: str,
    folder_id: str,
    folder_name: str,
    public_url: Optional[str],
) -> Optional[str]:
    if provider == "drive":
        remote = folder_id or "root"
        existing = (
            db.query(DriveConnection)
            .filter(DriveConnection.user_id == user.id, DriveConnection.folder_id == remote)
            .first()
        )
        if existing:
            existing.sync_status = "completed"
            existing.last_synced_at = _now()
            existing.last_error = None
            if folder_name:
                existing.folder_name = folder_name
            db.commit()
            return str(existing.id)
        connection = DriveConnection(
            user_id=user.id,
            folder_id=remote,
            folder_name=folder_name or "Google Drive",
            folder_url=(
                public_url
                if access_mode == "public"
                else f"https://drive.google.com/drive/folders/{remote}"
            ),
            access_mode="public" if access_mode == "public" else "oauth",
            enabled=True,
            sync_status="completed",
            last_synced_at=_now(),
        )
        db.add(connection)
        db.commit()
        return str(connection.id)

    if provider == "dropbox":
        kind = "link" if access_mode == "public" else "oauth"
        remote = folder_id or public_url or "root"
        existing = (
            db.query(DropboxConnection)
            .filter(
                DropboxConnection.user_id == user.id,
                DropboxConnection.connection_kind == kind,
                DropboxConnection.remote_folder_id == remote[:255],
            )
            .first()
        )
        if existing:
            existing.sync_status = "completed"
            existing.last_synced_at = _now()
            existing.last_error = None
            db.commit()
            return str(existing.id)
        connection = DropboxConnection(
            user_id=user.id,
            connection_kind=kind,
            remote_folder_id=remote[:255],
            folder_path=folder_id or "",
            shared_link=public_url if kind == "link" else None,
            folder_name=folder_name or "Dropbox",
            folder_url=public_url,
            enabled=True,
            sync_status="completed",
            last_synced_at=_now(),
        )
        db.add(connection)
        db.commit()
        return str(connection.id)

    kind = "link" if access_mode == "public" else "oauth"
    remote = (folder_id or public_url or "root")[:255]
    existing = (
        db.query(OneDriveConnection)
        .filter(
            OneDriveConnection.user_id == user.id,
            OneDriveConnection.connection_kind == kind,
            OneDriveConnection.remote_folder_id == remote,
        )
        .first()
    )
    if existing:
        existing.sync_status = "completed"
        existing.last_synced_at = _now()
        existing.last_error = None
        db.commit()
        return str(existing.id)
    connection = OneDriveConnection(
        user_id=user.id,
        connection_kind=kind,
        remote_folder_id=remote,
        folder_path=folder_id or "",
        shared_link=public_url if kind == "link" else None,
        folder_name=folder_name or "OneDrive",
        folder_url=public_url,
        enabled=True,
        sync_status="completed",
        last_synced_at=_now(),
    )
    db.add(connection)
    db.commit()
    return str(connection.id)


def import_selected(
    db: Session,
    user: User,
    *,
    provider: str,
    access_mode: str,
    files: list[dict[str, Any]],
    folder_id: str = "",
    folder_name: str = "",
    public_url: Optional[str] = None,
    retry_failed: bool = False,
    background_tasks=None,
) -> dict[str, Any]:
    from app.services.ingest_control import clear_cancel_for_requeue

    adapter = get_provider(provider, db, user)
    results: list[dict[str, Any]] = []
    source_id = None
    try:
        source_id = _remember_source(
            db,
            user,
            provider=provider,
            access_mode=access_mode,
            folder_id=folder_id,
            folder_name=folder_name,
            public_url=public_url,
        )
    except IntegrityError:
        db.rollback()
        logger.info("Cloud source already attached for user %s", user.id)

    for entry in files:
        file_id = str(entry.get("file_id") or "").strip()
        name = str(entry.get("name") or file_id or "document.pdf")
        if not file_id:
            results.append(
                {
                    "file_id": file_id,
                    "name": name,
                    "status": "failed",
                    "error": "Missing file id",
                }
            )
            continue

        existing = _find_existing(db, user, provider, file_id)
        if existing and not existing.is_deleted and existing.lifecycle_status != LIFECYCLE_USER_DELETED:
            stuck_cancelled = bool(getattr(existing, "cancel_requested", False)) and existing.status in {
                "pending",
                "queued",
                "cancelled",
                "processing",
            }
            if existing.status == "failed" and retry_failed:
                pass
            elif stuck_cancelled:
                # Cancel left the row pending/queued; allow re-import to clear and run.
                pass
            elif existing.status in {"ready", "pending", "processing", "queued"}:
                results.append(
                    {
                        "file_id": file_id,
                        "name": name,
                        "status": "duplicate",
                        "document_id": str(existing.id),
                        "document_status": existing.status,
                        "error": None,
                    }
                )
                continue

        if provider == "dropbox":
            tombstone = (
                db.query(DropboxDocumentTombstone)
                .filter(
                    DropboxDocumentTombstone.user_id == user.id,
                    DropboxDocumentTombstone.external_file_id == file_id,
                )
                .first()
            )
            if tombstone and not retry_failed:
                # Explicit re-import clears the deletion marker.
                db.delete(tombstone)
                db.commit()

        try:
            data = adapter.getFileContent(
                file_id,
                access_mode=access_mode,
                public_url=public_url,
                path=entry.get("path"),
                name=name,
            )
            if not looks_like_pdf(data):
                raise CloudProviderError(
                    "The downloaded file is not a PDF.",
                    400,
                    "INVALID_PDF",
                )
            limit = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
            if len(data) > limit:
                raise CloudProviderError(
                    f"This PDF exceeds the {settings.MAX_UPLOAD_SIZE_MB} MB limit.",
                    400,
                    "FILE_TOO_LARGE",
                )

            stored_filename, filepath = _prepare_working_copy(str(user.id), data)
            if existing:
                clear_cancel_for_requeue(existing)
                existing.filename = stored_filename
                existing.original_name = name
                existing.file_size = len(data)
                existing.status = "pending"
                existing.error_message = None
                existing.processing_progress = 0
                existing.processing_stage = "queued"
                existing.is_deleted = False
                existing.deleted_at = None
                existing.lifecycle_status = LIFECYCLE_ACTIVE
                document = existing
            else:
                document = Document(
                    user_id=user.id,
                    filename=stored_filename,
                    original_name=name if name.lower().endswith(".pdf") else f"{name}.pdf",
                    file_size=len(data),
                    status="pending",
                    lifecycle_status=LIFECYCLE_ACTIVE,
                )
                if provider == "drive":
                    document.drive_file_id = file_id
                    document.drive_folder_id = folder_id or None
                    document.drive_modified_time = entry.get("modified_at")
                    document.drive_synced_at = _now()
                    document.source_type = DOCUMENT_SOURCE_DRIVE
                    document.external_file_id = file_id
                    document.external_folder_id = folder_id or None
                elif provider == "dropbox":
                    document.source_type = (
                        DOCUMENT_SOURCE_DROPBOX_LINK
                        if access_mode == "public"
                        else DOCUMENT_SOURCE_DROPBOX
                    )
                    document.external_file_id = file_id
                    document.external_folder_id = (folder_id or "")[:255] or None
                    document.external_synced_at = _now()
                else:
                    document.source_type = (
                        DOCUMENT_SOURCE_ONEDRIVE_LINK
                        if access_mode == "public"
                        else DOCUMENT_SOURCE_ONEDRIVE
                    )
                    document.external_file_id = file_id
                    document.external_folder_id = (folder_id or "root")[:255]
                    document.external_revision = entry.get("modified_at")
                    document.external_synced_at = _now()
                db.add(document)
            db.commit()
            db.refresh(document)
            _mirror_to_s3(str(user.id), document.filename, filepath)
            _enqueue(document, filepath, background_tasks=background_tasks, db=db)
            results.append(
                {
                    "file_id": file_id,
                    "name": name,
                    "status": "queued",
                    "document_id": str(document.id),
                    "document_status": document.status,
                    "error": None,
                }
            )
        except IntegrityError:
            db.rollback()
            results.append(
                {
                    "file_id": file_id,
                    "name": name,
                    "status": "duplicate",
                    "error": "This file is already imported.",
                }
            )
        except CloudProviderError as exc:
            db.rollback()
            results.append(
                {
                    "file_id": file_id,
                    "name": name,
                    "status": "failed",
                    "error": exc.message,
                }
            )
        except Exception as exc:
            db.rollback()
            logger.exception("Cloud import failed for %s file %s", provider, file_id)
            results.append(
                {
                    "file_id": file_id,
                    "name": name,
                    "status": "failed",
                    "error": "Could not import this file.",
                }
            )
            _ = exc

    return {
        "provider": provider,
        "source_id": source_id,
        "results": results,
        "queued": sum(1 for row in results if row["status"] == "queued"),
        "duplicates": sum(1 for row in results if row["status"] == "duplicate"),
        "failed": sum(1 for row in results if row["status"] == "failed"),
    }


def import_status(db: Session, user: User, document_ids: list[str]) -> list[dict[str, Any]]:
    if not document_ids:
        return []
    rows = (
        db.query(Document)
        .filter(Document.user_id == user.id, Document.id.in_(document_ids))
        .all()
    )
    by_id = {str(row.id): row for row in rows}
    payload = []
    for document_id in document_ids:
        row = by_id.get(document_id)
        if not row:
            payload.append(
                {
                    "document_id": document_id,
                    "status": "missing",
                    "processing_progress": 0,
                    "processing_stage": None,
                    "error_message": "Document not found",
                    "original_name": None,
                }
            )
            continue
        payload.append(
            {
                "document_id": str(row.id),
                "status": row.status,
                "processing_progress": row.processing_progress or 0,
                "processing_stage": row.processing_stage,
                "error_message": row.error_message,
                "original_name": row.original_name,
                "page_count": row.page_count or 0,
            }
        )
    return payload


def retry_failed(
    db: Session,
    user: User,
    document_ids: list[str],
    background_tasks=None,
) -> list[dict[str, Any]]:
    from app.services.ingest_control import clear_cancel_for_requeue

    results = []
    for document_id in document_ids:
        document = (
            db.query(Document)
            .filter(Document.id == document_id, Document.user_id == user.id)
            .first()
        )
        if not document:
            results.append({"document_id": document_id, "status": "missing"})
            continue
        stuck_cancelled = bool(getattr(document, "cancel_requested", False)) and document.status in {
            "pending",
            "queued",
            "cancelled",
        }
        if document.status != "failed" and not stuck_cancelled:
            results.append(
                {
                    "document_id": str(document.id),
                    "status": document.status,
                    "error": "Only failed or stuck-cancelled imports can be retried.",
                }
            )
            continue
        filepath = os.path.join(settings.UPLOAD_DIR, str(user.id), document.filename)
        if not os.path.exists(filepath):
            results.append(
                {
                    "document_id": str(document.id),
                    "status": "failed",
                    "error": "The working copy is no longer available. Import the file again.",
                }
            )
            continue
        clear_cancel_for_requeue(document)
        document.status = "pending"
        document.error_message = None
        document.processing_progress = 0
        document.processing_stage = "queued"
        document.retry_count = (document.retry_count or 0) + 1
        db.commit()
        _enqueue(document, filepath, background_tasks=background_tasks, db=db)
        results.append({"document_id": str(document.id), "status": "queued"})
    return results


def preview_bytes(
    db: Session,
    user: User,
    *,
    provider: str,
    file_id: str,
    access_mode: str,
    public_url: Optional[str] = None,
    path: Optional[str] = None,
    name: Optional[str] = None,
) -> tuple[bytes, dict[str, Any]]:
    adapter = get_provider(provider, db, user)
    meta = adapter.getFileMetadata(
        file_id,
        access_mode=access_mode,
        public_url=public_url,
        path=path,
        name=name,
    )
    data = adapter.getFileContent(
        file_id,
        access_mode=access_mode,
        public_url=public_url,
        path=path,
        name=name or meta.get("name"),
    )
    if not looks_like_pdf(data):
        raise CloudProviderError("The file is not a PDF.", 400, "INVALID_PDF")
    page_count = None
    try:
        import fitz

        with fitz.open(stream=data, filetype="pdf") as doc:
            page_count = doc.page_count
    except Exception:
        page_count = None
    meta["page_count"] = page_count
    meta["size"] = meta.get("size") or len(data)
    return data, meta
