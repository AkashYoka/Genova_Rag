"""
Document management routes — upload, list, delete, and serve PDF files.
Background ingestion via Celery workers.
"""
import os
import sys
import uuid
import json
import logging
import asyncio
import concurrent.futures
import re
from datetime import datetime, timezone
from typing import List, Optional
from pathlib import Path
import shutil
import socket
import ipaddress
import tempfile
from urllib.parse import quote, urlparse
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status, Query, BackgroundTasks, Request, Form
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session
from sqlalchemy import select, func

from app.database import get_db
from app.exceptions import (
    ExternalServiceException,
    NotFoundException,
    ValidationException,
    ConflictException,
    AppException,
)
from app.models import User, Document
from app.schemas import (
    DocumentResponse,
    DocumentListResponse,
    DocumentStatusResponse,
    DocumentUpdate,
    ChunkSettings,
    UploadUrl,
    BatchUploadResponse,
)
from app.auth import get_current_user
from app.config import get_settings
from app.services.layout_parser import AdvancedPDFParser
from app.services import s3_storage

try:
    from crawl4ai import AsyncWebCrawler
    from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig
except ImportError as exc:
    AsyncWebCrawler = None
    BrowserConfig = None
    CrawlerRunConfig = None
    CRAWL4AI_IMPORT_ERROR = exc
else:
    CRAWL4AI_IMPORT_ERROR = None

from sqlalchemy import select
logger = logging.getLogger(__name__)
settings = get_settings()

router = APIRouter(prefix="/documents", tags=["Documents"])


def _mirror_document_to_s3(user_id: str, filename: str, filepath: str) -> Optional[str]:
    """Upload a working file into the user's ``pdfs/`` folder.

    Returns the S3 object key on success. For PDFs this is required — callers
    must not keep a permanent local copy. Non-PDF uploads may still fall back
    to local disk when S3 is not configured.
    """
    if not s3_storage.is_configured():
        return None
    try:
        return s3_storage.upload_pdf(str(user_id), filename, filepath)
    except s3_storage.S3StorageError as exc:
        logger.error(
            "S3 storage failed for user %s (%s): %s", user_id, filename, exc
        )
        raise ExternalServiceException(
            "s3",
            "Could not store the document in AWS S3. Upload was not completed.",
        ) from exc


def _persist_upload_to_s3(
    *,
    user_id: str,
    stored_filename: str,
    temp_path: str,
    ext: str,
) -> tuple[str, int, str]:
    """Persist a validated upload to S3 and return ``(s3_key, size, backend)``.

    PDF uploads always go to ``s3://…/NoteBase/{user_id}/pdfs/`` and are never
    kept under ``UPLOAD_DIR``. Raises when S3 is unavailable for PDFs.
    """
    file_size = Path(temp_path).stat().st_size
    if ext == "pdf" and not s3_storage.is_configured():
        raise ExternalServiceException(
            "s3",
            "PDF uploads require AWS S3. Set AWS_S3_BUCKET and AWS credentials.",
        )

    if s3_storage.is_configured():
        s3_key = _mirror_document_to_s3(user_id, stored_filename, temp_path)
        if not s3_key:
            raise ExternalServiceException(
                "s3",
                "Could not store the document in AWS S3. Upload was not completed.",
            )
        return s3_key, file_size, "s3"

    # Legacy non-PDF path when S3 is not configured.
    user_dir = os.path.join(settings.UPLOAD_DIR, user_id)
    os.makedirs(user_dir, exist_ok=True)
    filepath = os.path.join(user_dir, stored_filename)
    shutil.move(temp_path, filepath)
    return "", Path(filepath).stat().st_size, "local"


def _queue_ingest(
    *,
    document_id,
    filepath: str,
    original_name: str,
    user_id: str,
    background_tasks: Optional[BackgroundTasks],
    db: Optional[Session] = None,
) -> str:
    """Queue ingestion with a per-user concurrency cap.

    When the user already has ``INGEST_MAX_ACTIVE_PER_USER`` documents
    processing, the new document stays ``pending`` / ``queued`` until a slot
    frees (see ``schedule_next_for_user``).
    """
    from app.database import SessionLocal
    from app.services.ingest_scheduler import enqueue_or_wait

    owns_session = db is None
    session = db or SessionLocal()
    try:
        doc = session.query(Document).filter(Document.id == document_id).first()
        if not doc:
            logger.error("Cannot queue ingest; document %s missing", document_id)
            return f"missing_{uuid.uuid4().hex}"
        return enqueue_or_wait(
            db=session,
            doc=doc,
            filepath=filepath,
            original_name=original_name,
            user_id=str(user_id),
            background_tasks=background_tasks,
        )
    finally:
        if owns_session:
            session.close()


ALLOWED_MIME_TYPES = settings.ALLOWED_MIME_TYPES

def _deserialize_doc(doc: Document) -> DocumentResponse:
    """Return a DocumentResponse with extracted_urls parsed from JSON string."""
    import json as _json
    response = DocumentResponse.model_validate(doc)
    if doc.extracted_urls:
        try:
            response = response.model_copy(
                update={"extracted_urls": _json.loads(doc.extracted_urls)}
            )
        except Exception:
            response = response.model_copy(update={"extracted_urls": []})
    return response

def _get_documents_query(
    db: Session,
    user_id: str,
    q: Optional[str] = None,
):
    """
    Build a filtered SQLAlchemy select query for documents belonging to a user.

    Applies an optional case-insensitive substring filter on ``original_name``.
    Does NOT apply pagination – callers are responsible for ``.limit()`` /
    ``.offset()`` so this helper stays reusable.

    Args:
        db:      Active database session.
        user_id: ID of the authenticated user whose documents to query.
        q:       Optional keyword to filter document names (case-insensitive).

    Returns:
        A SQLAlchemy ``Select`` statement ready for count or paginated execution.
    """
    base_query = (
        select(Document)
        .where(
            Document.user_id == user_id,
            Document.is_deleted.is_(False),
        )
    )

    if q and q.strip():
        pattern = f"%{q.strip()}%"
        base_query = base_query.where(
            Document.original_name.ilike(pattern)
        )

    return base_query

async def validate_upload(file: UploadFile):
    """Validate an uploaded file and save it to a temporary file.

    Checks the file extension, size (against `settings.MAX_UPLOAD_SIZE_MB`),
    MIME type via libmagic, and performs deep validation by attempting to
    parse the file (PDF with pypdf, DOCX with python-docx). On success,
    returns the path to a temporary saved file. 

    Args:
        file: The FastAPI UploadFile object to validate.

    Returns:
        str: Path to the temporary saved file that passed all validations.
    
    Raises:
        HTTPException: With status code 400 if:
            - No filename is provided.
            - The file extension is not allowed. (only .pdf or .docx)
            - The file size exceeds the maximum limit.
            - The MIME type does not match allowed types for the extension.
            - The file is corrupted or cannot be parsed. (invalid PDF/DOCX)
        HTTPException: With status code 500 if:
            - 'python-magic' dependency is missing on the server.
    """
    if not file.filename:
        raise ValidationException("No filename provided")

    ext = Path(file.filename).suffix.lower()

    # extension without leading dot in settings
    if ext.lstrip(".") not in settings.ALLOWED_EXTENSIONS:
        raise ValidationException("Only PDF, DOCX, TEXT, AND MARKDOWN files are allowed")

    # save to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        # UploadFile.file is a file-like object
        shutil.copyfileobj(file.file, tmp)
        temp_path = tmp.name

    try:
        size = Path(temp_path).stat().st_size

        if size > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
            Path(temp_path).unlink(missing_ok=True)
            raise ValidationException("File too large")

        # libmagic may be missing or broken on Windows when pure python-magic
        # shadows python-magic-bin. Fall back to mimetypes + deep parse below.
        mime = None
        try:
            import magic

            mime = magic.from_file(temp_path, mime=True)
        except Exception as exc:
            logger.warning(
                "python-magic unavailable (%s); falling back to extension/mimetype checks",
                exc,
            )
            import mimetypes

            mime, _ = mimetypes.guess_type(file.filename or temp_path)
            mime = mime or {
                ".pdf": "application/pdf",
                ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ".txt": "text/plain",
                ".md": "text/markdown",
            }.get(ext)

        allowed = ALLOWED_MIME_TYPES.get(ext, [])
        if mime not in allowed:
            Path(temp_path).unlink(missing_ok=True)
            raise ValidationException(f"Invalid file type: {mime}")

        if ext == ".pdf":
            with open(temp_path, "rb") as handle:
                prefix = handle.read(1024)
            if b"%PDF" not in prefix:
                Path(temp_path).unlink(missing_ok=True)
                raise ValidationException("Corrupted or invalid file")

        # Deep validation: try to parse the file — import parsers lazily
        try:
            if ext == ".pdf":
                from pypdf import PdfReader

                reader = PdfReader(temp_path)
                if getattr(reader, "is_encrypted", False):
                    Path(temp_path).unlink(missing_ok=True)
                    raise ValidationException("Encrypted documents cannot be processed")
                max_pages = int(getattr(settings, "PDF_SECURITY_MAX_PAGES", 400) or 400)
                if len(reader.pages) > max_pages:
                    Path(temp_path).unlink(missing_ok=True)
                    raise ValidationException("This document exceeds the allowed size or complexity limits.")
                if len(reader.pages) == 0:
                    Path(temp_path).unlink(missing_ok=True)
                    raise ValidationException("Corrupted or invalid file")
            elif ext == ".docx":
                from docx import Document as DocxDocument

                DocxDocument(temp_path)
        except Exception:
            Path(temp_path).unlink(missing_ok=True)
            raise ValidationException("Corrupted or invalid file")

        return temp_path

    finally:
        """If an exception was raised above it will propagate; caller should
        remove the temp file when appropriate. We don't unlink here because
        caller will move the file on success."""
        pass


def _crawl_in_new_loop(url: str) -> str:
    """Run the async crawler in a fresh event loop on a worker thread.
    On Windows this must be a ProactorEventLoop to support subprocesses.
    """
    if sys.platform == "win32":
        loop = asyncio.ProactorEventLoop()
    else:
        loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        async def _crawl():
            browser_config = BrowserConfig()
            run_config = CrawlerRunConfig(
                excluded_tags=['form', 'header'],

                # Content processing
                process_iframes=True,
                # remove_overlay_elements=True,

                # Cache control
                # cache_mode=CacheMode.ENABLED
            )
            async with AsyncWebCrawler(config=browser_config) as crawler:
                result = await crawler.arun(url=url, config=run_config)
                return result.markdown or ""
        return loop.run_until_complete(_crawl())
    finally:
        loop.close()

@router.post("/upload", response_model=DocumentResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    request: Request = None,
    file: UploadFile = File(...),
    chunk_size: int = Form(1000),
    chunk_overlap: int = Form(200),
    background_tasks: BackgroundTasks = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # ── Validate file type ───────────────────────────
    if not file.filename:
        raise ValidationException("No filename provided")

    # ── Validate chunking params ─────────────────────
    if chunk_size < 100 or chunk_size > 2000:
        raise ValidationException("Chunk size must be between 100 and 2000")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValidationException("Chunk overlap must be non-negative and less than chunk_size")

    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise ValidationException(
            f"File type '.{ext}' not supported. Allowed: {', '.join(settings.ALLOWED_EXTENSIONS)}",
        )

    # ── Validate, upload to S3 (PDFs never stay on local disk) ──
    temp_path = await validate_upload(file)
    stored_filename = f"{uuid.uuid4().hex}.{ext}"
    ingest_path = temp_path
    try:
        s3_key, file_size, storage_backend = _persist_upload_to_s3(
            user_id=user.id,
            stored_filename=stored_filename,
            temp_path=temp_path,
            ext=ext,
        )
        if storage_backend == "local":
            ingest_path = os.path.join(settings.UPLOAD_DIR, user.id, stored_filename)
            temp_path = None  # moved into UPLOAD_DIR

        # ── Create database record (metadata + S3 key) ──
        document = Document(
            user_id=user.id,
            filename=stored_filename,
            original_name=file.filename,
            file_size=file_size,
            status="pending",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            s3_key=s3_key or None,
            storage_backend=storage_backend,
        )
        db.add(document)
        db.commit()
        db.refresh(document)

        # When Redis is down Celery runs task_always_eager=True, which would block
        # this HTTP request for the entire ingest. Prefer BackgroundTasks then.
        task_id = _queue_ingest(
            document_id=document.id,
            filepath=ingest_path if storage_backend == "local" else "",
            original_name=file.filename,
            user_id=user.id,
            background_tasks=background_tasks,
        )
        if task_id.startswith("local_"):
            logger.info(
                "Queued document %s via BackgroundTasks (Celery eager/fallback)",
                document.id,
            )
    finally:
        # S3 is the system of record — drop the validated temp file.
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)

    return DocumentResponse.model_validate(document).model_copy(update={"task_id": task_id})

@router.post("/upload/batch", response_model=BatchUploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def batch_upload_documents(
    files: List[UploadFile] = File(...),
    chunk_size: int = Form(1000),
    chunk_overlap: int = Form(200),
    background_tasks: BackgroundTasks = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Accept multiple files and enqueue parallel ingestion tasks.

    Each file is validated and saved independently. Successfully saved files
    are committed to the database and dispatched to Celery (or the in-process
    fallback). Files that fail validation are recorded in the ``failed`` list
    and do not block the remaining uploads.

    Args:
        files:            One or more uploaded files (PDF, DOCX, TXT, MD).
        chunk_size:       Text chunk size for RAG ingestion (100–2000).
        chunk_overlap:    Overlap between consecutive chunks (0 < chunk_size).
        background_tasks: FastAPI hook for in-process fallback execution.
        user:             Authenticated user injected by get_current_user.
        db:               Database session injected by get_db.

    Returns:
        BatchUploadResponse with the list of created documents, their task
        IDs, total accepted count, and any filenames that were rejected.
    """
    if not files:
        raise ValidationException("No files provided")

    if chunk_size < 100 or chunk_size > 2000:
        raise ValidationException("Chunk size must be between 100 and 2000")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValidationException("Chunk overlap must be non-negative and less than chunk_size")

    created_documents: List[DocumentResponse] = []
    task_ids: List[str] = []
    failed: List[str] = []

    for file in files:
        filename = file.filename or "unknown"
        temp_path: Optional[str] = None
        try:
            if not file.filename:
                raise ValidationException("No filename provided")

            ext = file.filename.rsplit(".", 1)[-1].lower()
            if ext not in settings.ALLOWED_EXTENSIONS:
                raise ValidationException(
                    f"File type '.{ext}' not supported. Allowed: {', '.join(settings.ALLOWED_EXTENSIONS)}"
                )

            temp_path = await validate_upload(file)
            stored_filename = f"{uuid.uuid4().hex}.{ext}"
            s3_key, file_size, storage_backend = _persist_upload_to_s3(
                user_id=user.id,
                stored_filename=stored_filename,
                temp_path=temp_path,
                ext=ext,
            )
            ingest_path = ""
            if storage_backend == "local":
                ingest_path = os.path.join(settings.UPLOAD_DIR, user.id, stored_filename)
                temp_path = None

            document = Document(
                user_id=user.id,
                filename=stored_filename,
                original_name=file.filename,
                file_size=file_size,
                status="pending",
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                s3_key=s3_key or None,
                storage_backend=storage_backend,
            )
            db.add(document)
            db.commit()
            db.refresh(document)

            task_id = _queue_ingest(
                document_id=document.id,
                filepath=ingest_path,
                original_name=file.filename,
                user_id=user.id,
                background_tasks=background_tasks,
            )

            created_documents.append(
                DocumentResponse.model_validate(document).model_copy(update={"task_id": task_id})
            )
            task_ids.append(task_id)

        except (ValidationException, ExternalServiceException) as e:
            logger.warning(f"Batch upload: skipping '{filename}' — {e}")
            failed.append(filename)
        except Exception as e:
            logger.error(f"Batch upload: unexpected error for '{filename}' — {e}")
            failed.append(filename)
        finally:
            if temp_path:
                Path(temp_path).unlink(missing_ok=True)

    if not created_documents and failed:
        raise ValidationException(f"All files failed validation: {', '.join(failed)}")

    return BatchUploadResponse(
        documents=created_documents,
        task_ids=task_ids,
        total=len(created_documents),
        failed=failed,
    )

def _html_to_text(raw: bytes, content_type: str) -> str:
    """Best-effort HTML/plain extraction without a browser crawler."""
    text = raw.decode("utf-8", errors="replace")
    if "html" in (content_type or "").lower() or "<html" in text[:500].lower():
        # Strip scripts/styles then tags — untrusted content for RAG only.
        text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", text)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
    return text.strip()


@router.post("/urlupload", status_code=status.HTTP_202_ACCEPTED)
async def upload_document_url(
        payload: UploadUrl,
        request: Request = None,
        background_tasks: BackgroundTasks = None,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
):
    """Fetch a public URL with IP-pinned SSRF controls and ingest as text.

    Crawl4AI/Playwright is intentionally not used here: browser automation
    cannot guarantee connection-time IP pinning against DNS rebinding.
    """
    temp_path: Optional[str] = None
    try:
        from app.security.ssrf import SafeFetchError, fetch_url_safe, validate_public_url

        try:
            validate_public_url(payload.url)
            final_url, body, content_type = await asyncio.get_event_loop().run_in_executor(
                None, lambda: fetch_url_safe(payload.url)
            )
        except SafeFetchError as exc:
            raise ValidationException(str(exc)) from exc

        markdown = _html_to_text(body, content_type)
        if not markdown:
            raise ValidationException("No content could be extracted from the URL")

        parsed = urlparse(final_url or payload.url)


        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp.write(markdown)
            temp_path = tmp.name

        ext = "txt"
        stored_filename = f"{uuid.uuid4().hex}.{ext}"
        s3_key, file_size, storage_backend = _persist_upload_to_s3(
            user_id=user.id,
            stored_filename=stored_filename,
            temp_path=temp_path,
            ext=ext,
        )
        ingest_path = ""
        if storage_backend == "local":
            ingest_path = os.path.join(settings.UPLOAD_DIR, user.id, stored_filename)
            temp_path = None
        else:
            # S3 holds the object; drop the crawl temp file after metadata is saved.
            Path(temp_path).unlink(missing_ok=True)
            temp_path = None

        # ── Derive a human-readable name from the URL ─────────
        url_path = parsed.path.rstrip("/")
        original_name = f"{parsed.netloc}{url_path or ''}.txt"

        # Bind URL crawl metadata to request state and context variables
        if request is not None:
            request.state.filename = original_name
            request.state.filesize = file_size
        from app.observability import upload_filename_var, upload_filesize_var
        upload_filename_var.set(original_name)
        upload_filesize_var.set(file_size)
        logger.info(f"URL crawler crawl completed, starting ingestion: {original_name} ({file_size} bytes)")

        # ── Create database record ─────────────────────────────
        document = Document(
            user_id=user.id,
            filename=stored_filename,
            original_name=original_name,
            file_size=file_size,
            status="pending",
            s3_key=s3_key or None,
            storage_backend=storage_backend,
        )
        db.add(document)
        db.commit()
        db.refresh(document)

        task_id = _queue_ingest(
            document_id=document.id,
            filepath=ingest_path,
            original_name=original_name,
            user_id=user.id,
            background_tasks=background_tasks,
        )

        return DocumentResponse.model_validate(document).model_copy(update={"task_id": task_id})

    except AppException:
        raise
    except ValueError:
        raise ValidationException("Invalid URL")
    except Exception as e:
        logger.error(f"URL upload error: {e}")
        raise ValidationException(f"Something went wrong with URL processing: {str(e)}")
    finally:
        '''Runs whether the request succeeded, raised an HTTPException,
        or hit an unexpected error — no temp files are ever left behind.'''
        if temp_path is not None:
            Path(temp_path).unlink(missing_ok=True)

@router.get("/trash", response_model=DocumentListResponse)
def list_trash(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """
    List all soft-deleted documents for the authenticated user.
    """
    docs = db.query(Document).filter(
        Document.user_id == user.id,
        Document.is_deleted.is_(True)
    ).order_by(Document.deleted_at.desc()).all()
    
    return DocumentListResponse(
        items=[_deserialize_doc(d) for d in docs],
        total=len(docs),
        page=1,
        pages=1,
        total_pages=1,
        limit=20
    )

@router.post("/{document_id}/restore", response_model=DocumentResponse)
def restore_document(document_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """
    Restore a soft-deleted document.
    """
    doc = db.query(Document).filter(
        Document.id == document_id, 
        Document.user_id == user.id, 
        Document.is_deleted.is_(True)
    ).first()
    
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found in trash")

    # Dropbox deletions are final until the user explicitly re-imports the file
    # from Settings → Integrations → Dropbox (which also re-runs ingestion).
    from app.models import LIFECYCLE_USER_DELETED

    if doc.lifecycle_status == LIFECYCLE_USER_DELETED:
        raise ValidationException(
            "This Dropbox file was removed from Genova. Re-import it from "
            "Settings → Integrations → Dropbox to make it searchable again."
        )

    doc.is_deleted = False
    doc.deleted_at = None

    # If trash interrupted an incomplete ingest, clear cancel and requeue.
    # Ready docs keep vectors — only clear the trash-time cancel flag.
    requeue = False
    if (doc.status or "") == "ready":
        doc.cancel_requested = False
        doc.pause_requested = False
    elif (doc.status or "") in ("cancelled", "failed", "processing", "pausing") or bool(
        getattr(doc, "cancel_requested", False)
    ):
        from app.services.ingest_control import clear_cancel_for_requeue

        clear_cancel_for_requeue(doc)
        doc.status = "pending"
        doc.processing_stage = "queued"
        requeue = True

    db.commit()
    db.refresh(doc)

    task_id = None
    if requeue:
        task_id = _queue_ingest_for_document(doc, user.id, None)
        db.refresh(doc)

    response = DocumentResponse.model_validate(doc)
    if task_id:
        response = response.model_copy(update={"task_id": task_id})
    return response


@router.delete("/trash", status_code=status.HTTP_200_OK)
def empty_trash(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Permanently delete every soft-deleted document for the current user."""
    from app.services.cleanup import _hard_delete_document

    docs = (
        db.query(Document)
        .filter(Document.user_id == user.id, Document.is_deleted.is_(True))
        .all()
    )
    deleted = 0
    for doc in docs:
        name = doc.original_name
        _hard_delete_document(db, doc)
        deleted += 1
        logging.getLogger(__name__).info(
            "Permanently deleted trash document '%s' for user %s", name, user.id
        )
    db.commit()
    return {
        "message": f"Permanently deleted {deleted} document{'s' if deleted != 1 else ''} from trash",
        "deleted": deleted,
    }


@router.delete("/{document_id}/permanent", status_code=status.HTTP_200_OK)
def permanently_delete_document(
    document_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Permanently delete one document that is already in trash (irreversible)."""
    from app.services.cleanup import _hard_delete_document

    doc = (
        db.query(Document)
        .filter(
            Document.id == document_id,
            Document.user_id == user.id,
            Document.is_deleted.is_(True),
        )
        .first()
    )
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found in trash")

    name = doc.original_name
    _hard_delete_document(db, doc)
    db.commit()
    return {"message": f"Document '{name}' permanently deleted"}


@router.get("/{document_id}/status", response_model=DocumentStatusResponse)
def get_document_status(
    document_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Poll processing status for a single uploaded document.

    This endpoint lets clients refresh the upload lifecycle without fetching
    the entire document list. The returned status is one of the existing
    document states: pending, processing, ready, or failed.
    """
    doc = db.query(Document).filter(
        Document.id == document_id,
        Document.user_id == user.id,
        Document.is_deleted.is_(False),
    ).first()

    if not doc:
        raise NotFoundException("Document")

    return DocumentStatusResponse.model_validate(doc)


@router.get("/", response_model=DocumentListResponse)
def list_documents(
    page: int = Query(1, ge=1, description="Page number (1-indexed)"),
    per_page: int = Query(20, ge=1, le=100, description="Results per page"),
    limit: int = Query(None, ge=1, le=100, description="Alias for per_page"),
    q: Optional[str] = Query(None, description="Filter by document name (case-insensitive)"),
    query: Optional[str] = Query(None, description="Alias for q – filter by document name"),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    List documents for the authenticated user with offset pagination and
    optional keyword search on document names.
    """
    effective_limit = limit if limit is not None else per_page
    effective_query = query if query is not None else q
    skip = (page - 1) * effective_limit

    query_obj = db.query(Document).filter(
        Document.user_id == user.id,
        Document.is_deleted.is_(False),
    )
    if effective_query and effective_query.strip():
        query_obj = query_obj.filter(Document.original_name.ilike(f"%{effective_query.strip()}%"))

    total = query_obj.count()
    docs = query_obj.order_by(Document.uploaded_at.desc()).offset(skip).limit(effective_limit).all()

    total_pages = max(1, (total + effective_limit - 1) // effective_limit)

    return DocumentListResponse(
        items=[_deserialize_doc(d) for d in docs],
        total=total,
        page=page,
        pages=total_pages,
        total_pages=total_pages,
        limit=effective_limit,
        query=effective_query,
    )


@router.patch("/{document_id}", response_model=DocumentResponse)
def update_document(
    document_id: str,
    update: DocumentUpdate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Update an uploaded document's metadata (name and/or summary) without
    changing its stored file or vector data.

    Both fields are optional so callers can send a partial update.  If a field
    is not present (or is null) it will be left unchanged.  To clear the
    current summary send an explicit empty string.
    """
    # Same ownership filter as other document routes — avoid IDOR existence oracle
    # (non-owned docs must look identical to missing docs → 404, not 403).
    doc = db.query(Document).filter(
        Document.id == document_id,
        Document.user_id == user.id,
        Document.is_deleted.is_(False),
    ).first()

    if not doc:
        raise NotFoundException("Document")

    if update.name is not None:
        doc.original_name = update.name
    if update.summary is not None:
        stripped = update.summary.strip()
        doc.summary = stripped if stripped else None

    db.commit()
    db.refresh(doc)

    return _deserialize_doc(doc)


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(
    document_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Retrieve a specific document by its ID for the authenticated user.

    Fetches the document that matches both the provided `document_id` and
    the current user's ID. If no such document exists, a 404 error is raised.

    Args:
        document_id: The unique identifier of the document to retrieve.
        user: The currently authenticated user, injected by the `get_current_user` dependency.
        db: Database session, injected by the `get_db` dependency.

    Returns:
        DocumentResponse: The document record that matches the criteria, validated against the response model
        (includes id, filename, original_name, file_size, status, etc.).

    Raises:
        HTTPException: With status code 404 if the document is not found or does not belong to the authenticated user.
    """
    doc = db.query(Document).filter(
        Document.id == document_id,
        Document.user_id == user.id,
        Document.is_deleted.is_(False),
    ).first()

    if not doc:
        raise NotFoundException("Document")

    return _deserialize_doc(doc)


@router.get("/{document_id}/pdf")
def serve_pdf(
    document_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Serve the PDF file for the document viewer.

    Retrieves the document from the database to verify ownership, then
    returns the actual PDF file from disk as a downloadable response.

    Args:
        document_id: The unique identifier of the document whose PDF is to be served.
        user: The currently authenticated user, injected by the `get_current_user` dependency.
        db: Database session, injected by the `get_db` dependency.

    Returns:
        FileResponse: A FastAPI FileResponse object that streams the PDF
        file to the client with the correct media type and original filename.
    
    Raises:
        HTTPException: 404 if the document does not exist or does not belong
            to the authenticated user, or if the file is missing on disk.
    """
    doc = db.query(Document).filter(
        Document.id == document_id,
        Document.user_id == user.id,
        Document.is_deleted.is_(False),
    ).first()

    if not doc:
        raise NotFoundException("Document")

    # S3 is the system of record for uploads. Legacy local files are only used
    # when the document was stored before S3 integration.
    if s3_storage.is_configured() and (
        getattr(doc, "storage_backend", None) == "s3" or getattr(doc, "s3_key", None)
    ):
        try:
            stored = s3_storage.open_pdf(
                user.id,
                doc.filename,
                key=getattr(doc, "s3_key", None),
            )
        except s3_storage.S3StorageError as exc:
            logger.error(
                "S3 read failed for %s/%s: %s", user.id, doc.filename, exc
            )
            raise ExternalServiceException(
                "s3", "Could not retrieve the PDF from AWS S3."
            ) from exc
        if stored is None:
            raise NotFoundException("File")

        content_length = stored.content_length
        headers = {
            "Content-Disposition": (
                "inline; filename*=UTF-8''" + quote(doc.original_name)
            ),
            "Cache-Control": "private, max-age=0",
        }
        if content_length:
            headers["Content-Length"] = str(content_length)

        def stream_pdf():
            with stored:
                yield from stored.iter_chunks(chunk_size=64 * 1024)

        return StreamingResponse(
            stream_pdf(),
            media_type="application/pdf",
            headers=headers,
        )

    if s3_storage.is_configured():
        try:
            stored = s3_storage.open_pdf(
                user.id,
                doc.filename,
                key=getattr(doc, "s3_key", None),
            )
        except s3_storage.S3StorageError as exc:
            logger.warning(
                "S3 read failed for %s/%s: %s", user.id, doc.filename, exc
            )
            stored = None
        if stored is not None:
            content_length = stored.content_length
            headers = {
                "Content-Disposition": (
                    "inline; filename*=UTF-8''" + quote(doc.original_name)
                ),
                "Cache-Control": "private, max-age=0",
            }
            if content_length:
                headers["Content-Length"] = str(content_length)

            def stream_pdf_legacy():
                with stored:
                    yield from stored.iter_chunks(chunk_size=64 * 1024)

            return StreamingResponse(
                stream_pdf_legacy(),
                media_type="application/pdf",
                headers=headers,
            )

    filepath = os.path.join(settings.UPLOAD_DIR, user.id, doc.filename)

    if not os.path.exists(filepath):
        raise NotFoundException("File")

    return FileResponse(
        filepath,
        media_type="application/pdf",
        filename=doc.original_name,
    )


@router.delete("/{document_id}", status_code=status.HTTP_200_OK)
def delete_document(
    document_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Soft-delete a document so it moves to Trash and leaves Active lists.

    File, vectors, Knowledge Intelligence graph, and chat history are retained
    so restore can re-enable retrieval. Query/list endpoints filter
    ``is_deleted`` so trashed PDFs are excluded from future RAG answers.
    Permanent delete (trash purge) removes file/chunks/graph without touching
    conversation history.
    """
    doc = db.query(Document).filter(
        Document.id == document_id,
        Document.user_id == user.id,
        Document.is_deleted.is_(False),
    ).first()

    if not doc:
        raise NotFoundException("Document")

    original_name = doc.original_name

    doc.is_deleted = True
    doc.deleted_at = datetime.now(timezone.utc)

    # Stop in-flight / queued ingestion immediately (cooperative + Celery revoke).
    from app.services.ingest_control import request_cancel
    from app.services.ingest_scheduler import schedule_next_for_user

    request_cancel(doc, reason="trashed", revoke=True)
    # Promote another waiting upload for this user after trash frees a slot.
    # (Committed below with the soft-delete flags.)
    _promote_user_id = str(user.id)

    # Source-linked documents (Dropbox) remember the user's deletion intent so
    # autosync never re-imports them. Google Drive documents keep their existing
    # soft-delete behaviour untouched.
    from app.models import (
        DROPBOX_SOURCE_TYPES,
        LIFECYCLE_USER_DELETED,
        DropboxDocumentTombstone,
    )

    if (doc.source_type or "") in DROPBOX_SOURCE_TYPES and doc.external_file_id:
        doc.lifecycle_status = LIFECYCLE_USER_DELETED
        existing_tombstone = (
            db.query(DropboxDocumentTombstone)
            .filter(
                DropboxDocumentTombstone.user_id == user.id,
                DropboxDocumentTombstone.external_file_id == doc.external_file_id,
            )
            .first()
        )
        if not existing_tombstone:
            db.add(
                DropboxDocumentTombstone(
                    user_id=user.id,
                    external_file_id=doc.external_file_id,
                )
            )
    db.commit()
    schedule_next_for_user(_promote_user_id)

    return {"message": f"Document '{original_name}' deleted successfully"}


@router.post("/{document_id}/chunk_settings", response_model=DocumentResponse)
def update_chunk_settings(
    document_id: str,
    settings_update: ChunkSettings,
    background_tasks: BackgroundTasks = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Update chunking settings for a specific document.

    This endpoint allows users to update the chunk size and overlap for a document and calls _injest_document fucntion in the background to re-chunk the document with new chunk parameters.

    Args:
        document_id: The unique identifier of the document to update.
        settings_update: A ChunkSettings object containing the chunk_size and chunk_overlap values.
        background_tasks: FastAPI BackgroundTasks instance for in-process fallback execution.
        user: The currently authenticated user, injected by the `get_current_user` dependency.
        db: Database session, injected by the `get_db` dependency.

    Returns:
        DocumentResponse: The updated document record, validated against the response model.

    Raises:
        HTTPException: With status code 404 if the document is not found or does not belong to the authenticated user.
        HTTPException: With status code 409 if the document is currently processing (re-chunking would race a concurrent ingestion run).
        HTTPException: With status code 400 if the provided chunk size or overlap values are invalid (e.g., chunk size less than 100, or overlap greater than or equal to chunk size).
    """
    # Validate if the document exists and belongs to the user
    doc = db.query(Document).filter(
        Document.id == document_id,
        Document.user_id == user.id,
        Document.is_deleted.is_(False),
    ).first()

    if not doc:
        raise NotFoundException("Document")

    # Guard against re-queuing ingestion while a prior run for this same document is still actively processing. Without this, two
    # process_document runs can execute concurrently against the same document_id: store_chunks() in vectorstore.py performs a non-atomic
    # delete-then-batch-insert sequence, so one run's delete can fire in between the other run's delete-then-insert steps, corrupting the
    # vector store and leaving the database's chunk_count out of sync with whatever vectors actually survive.
    if doc.status == "processing":
        raise ConflictException(
            "Document is still processing. Wait for the current run to "
            "finish before changing chunk settings."
        )

    if settings_update.chunk_size is not None:
        if settings_update.chunk_size < 100:
            raise ValidationException("Chunk size must be at least 100")
        doc.chunk_size = settings_update.chunk_size
    if settings_update.chunk_overlap is not None:
        chunk_size_val = settings_update.chunk_size if settings_update.chunk_size is not None else (doc.chunk_size or settings.CHUNK_SIZE)
        if settings_update.chunk_overlap >= chunk_size_val:
            raise ValidationException("Chunk overlap cannot be greater than or equal to chunk size")
        doc.chunk_overlap = settings_update.chunk_overlap    

    # Refresh the document record to update the chunk settings before re-ingestion
    db.commit()
    db.refresh(doc)

    from app.services.ingest_control import clear_cancel_for_requeue

    clear_cancel_for_requeue(doc)
    # Reset document status, chunk/page counts, summary to trigger re-ingestion with new chunk settings.
    doc.status = "pending"
    doc.chunk_count = 0
    doc.page_count = 0
    doc.summary = None
    db.commit()

    # Queue ingestion with updated chunk settings. The worker reads the new
    # settings from the document record (and materializes bytes from S3).
    legacy_path = os.path.join(settings.UPLOAD_DIR, user.id, doc.filename)
    ingest_path = (
        ""
        if getattr(doc, "s3_key", None) or getattr(doc, "storage_backend", None) == "s3"
        else legacy_path
    )
    task_id = _queue_ingest(
        document_id=doc.id,
        filepath=ingest_path,
        original_name=doc.original_name,
        user_id=user.id,
        background_tasks=background_tasks,
    )

    # Return the updated document record with new chunk settings
    return _deserialize_doc(doc).model_copy(update={"task_id": task_id})


@router.post("/{document_id}/retry", response_model=DocumentResponse)
def retry_document_processing(
    document_id: str,
    background_tasks: BackgroundTasks = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Retry processing for a failed document.

    Resets the document status back to 'pending', clears error fields,
    and re-queues the document for ingestion.
    """
    doc = db.query(Document).filter(
        Document.id == document_id,
        Document.user_id == user.id,
        Document.is_deleted.is_(False),
    ).first()

    if not doc:
        raise NotFoundException("Document")

    if doc.status not in ("failed", "cancelled"):
        raise ValidationException("Only failed or cancelled documents can be retried")

    from app.services.ingest_control import clear_cancel_for_requeue, empty_checkpoint

    clear_cancel_for_requeue(doc)
    doc.status = "pending"
    doc.processing_progress = 0
    doc.processing_stage = "queued"
    doc.error_message = None
    doc.last_error_traceback = None
    doc.completed_at = None
    doc.chunk_count = 0
    doc.page_count = 0
    doc.ingest_checkpoint = json.dumps(empty_checkpoint())
    db.commit()

    task_id = _queue_ingest_for_document(doc, user.id, background_tasks)
    return _deserialize_doc(doc).model_copy(update={"task_id": task_id})


def _queue_ingest_for_document(
    doc: Document,
    user_id: str,
    background_tasks: Optional[BackgroundTasks],
) -> str:
    """Resolve local/S3 path and enqueue ingest for an existing document row."""
    filepath = os.path.join(settings.UPLOAD_DIR, str(user_id), doc.filename)
    if os.path.exists(filepath) and not getattr(doc, "s3_key", None):
        try:
            s3_key = _mirror_document_to_s3(str(user_id), doc.filename, filepath)
            if s3_key:
                doc.s3_key = s3_key
                doc.storage_backend = "s3"
                Path(filepath).unlink(missing_ok=True)
                filepath = ""
        except ExternalServiceException:
            logger.warning(
                "Could not promote local file to S3 for %s; using local path",
                doc.id,
            )
    else:
        filepath = "" if getattr(doc, "s3_key", None) else filepath

    return _queue_ingest(
        document_id=doc.id,
        filepath=filepath,
        original_name=doc.original_name,
        user_id=str(user_id),
        background_tasks=background_tasks,
    )


@router.post("/{document_id}/pause", response_model=DocumentResponse)
def pause_document_processing(
    document_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Request a cooperative pause of an active ingestion job."""
    doc = db.query(Document).filter(
        Document.id == document_id,
        Document.user_id == user.id,
        Document.is_deleted.is_(False),
    ).first()
    if not doc:
        raise NotFoundException("Document")

    from app.services.ingest_control import request_pause

    try:
        request_pause(doc)
    except ValueError as exc:
        raise ValidationException(str(exc)) from exc

    db.commit()
    db.refresh(doc)
    return _deserialize_doc(doc)


@router.post("/{document_id}/resume", response_model=DocumentResponse)
def resume_document_processing(
    document_id: str,
    background_tasks: BackgroundTasks = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Resume a paused ingestion job from its last checkpoint."""
    doc = db.query(Document).filter(
        Document.id == document_id,
        Document.user_id == user.id,
        Document.is_deleted.is_(False),
    ).first()
    if not doc:
        raise NotFoundException("Document")

    if (doc.status or "") not in ("paused", "pausing"):
        raise ValidationException("Only paused documents can be resumed")

    from app.services.ingest_control import clear_pause_for_resume

    clear_pause_for_resume(doc)
    db.commit()

    task_id = _queue_ingest_for_document(doc, user.id, background_tasks)
    db.refresh(doc)
    return _deserialize_doc(doc).model_copy(update={"task_id": task_id})


@router.post("/{document_id}/cancel", response_model=DocumentResponse)
def cancel_document_processing(
    document_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Cancel an active or paused ingestion job (document stays in Active list)."""
    doc = db.query(Document).filter(
        Document.id == document_id,
        Document.user_id == user.id,
        Document.is_deleted.is_(False),
    ).first()
    if not doc:
        raise NotFoundException("Document")

    if (doc.status or "") not in (
        "pending",
        "processing",
        "pausing",
        "paused",
        "queued",
    ):
        raise ValidationException(
            "Only queued, processing, or paused documents can be cancelled"
        )

    from app.services.ingest_control import request_cancel
    from app.services.ingest_scheduler import schedule_next_for_user

    request_cancel(doc, reason="user_cancelled", revoke=True)
    db.commit()
    db.refresh(doc)
    schedule_next_for_user(str(user.id))
    return _deserialize_doc(doc)
