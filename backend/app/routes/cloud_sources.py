"""Unified cloud document sources: browse, preview, import, and OneDrive OAuth."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import quote

import jwt
from fastapi import APIRouter, BackgroundTasks, Depends, Query, status
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.config import get_settings
from app.database import get_db
from app.exceptions import AppException, ValidationException
from app.models import (
    ONEDRIVE_SOURCE_TYPES,
    Document,
    DriveConnection,
    DropboxConnection,
    OneDriveConnection,
    User,
)
from app.services import cloud_import
from app.services import onedrive_client as od
from app.services.cloud_providers import (
    PROVIDERS,
    CloudProviderError,
    get_provider,
    validate_public_url,
)
from app.services.oauth_popup import oauth_popup_done_redirect
from app.services.onedrive_client import (
    OneDriveError,
    OneDriveNotConfigured,
    map_oauth_error,
)

logger = logging.getLogger(__name__)
settings = get_settings()

router = APIRouter(tags=["Cloud sources"])

ONEDRIVE_STATE_TOKEN_TYPE = "onedrive_oauth_state"


class PublicLinkRequest(BaseModel):
    url: str = Field(..., min_length=5, max_length=2048)
    provider: Optional[str] = None


class ImportFile(BaseModel):
    file_id: str = Field(..., min_length=1, max_length=512)
    name: str = Field(default="document.pdf", max_length=255)
    path: Optional[str] = Field(default=None, max_length=1024)
    modified_at: Optional[str] = None


class ImportRequest(BaseModel):
    provider: str
    access_mode: str = "oauth"
    folder_id: str = ""
    folder_name: str = ""
    public_url: Optional[str] = None
    files: list[ImportFile] = Field(..., min_length=1, max_length=50)
    retry_failed: bool = False


class StatusRequest(BaseModel):
    document_ids: list[str] = Field(default_factory=list, max_length=100)


class RetryRequest(BaseModel):
    document_ids: list[str] = Field(..., min_length=1, max_length=50)


def _raise_cloud(exc: CloudProviderError) -> None:
    raise AppException(exc.code, exc.message, exc.status_code) from exc


def _create_state(user_id: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "type": ONEDRIVE_STATE_TOKEN_TYPE,
        "iat": now,
        "exp": now + timedelta(minutes=10),
    }
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def _decode_state(state_token: str) -> Optional[str]:
    try:
        payload = jwt.decode(
            state_token,
            settings.SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
        )
    except jwt.InvalidTokenError:
        return None
    if payload.get("type") != ONEDRIVE_STATE_TOKEN_TYPE:
        return None
    return payload.get("sub")


def _callback_page(title: str, message: str, success: bool):
    """Finish OAuth in a same-origin frontend bridge so the Settings popup works."""
    del title  # title kept for call-site compatibility
    return oauth_popup_done_redirect(
        provider="onedrive",
        success=success,
        message=message,
    )


def _counts(db: Session, user: User) -> dict[str, dict[str, int]]:
    drive_folders = (
        db.query(DriveConnection).filter(DriveConnection.user_id == user.id).count()
    )
    drive_docs = (
        db.query(Document)
        .filter(
            Document.user_id == user.id,
            Document.drive_file_id.isnot(None),
            Document.is_deleted.is_(False),
        )
        .count()
    )
    dropbox_folders = (
        db.query(DropboxConnection).filter(DropboxConnection.user_id == user.id).count()
    )
    dropbox_docs = (
        db.query(Document)
        .filter(
            Document.user_id == user.id,
            Document.source_type.in_(("dropbox", "dropbox_link")),
            Document.is_deleted.is_(False),
        )
        .count()
    )
    onedrive_folders = (
        db.query(OneDriveConnection)
        .filter(OneDriveConnection.user_id == user.id)
        .count()
    )
    onedrive_docs = (
        db.query(Document)
        .filter(
            Document.user_id == user.id,
            Document.source_type.in_(ONEDRIVE_SOURCE_TYPES),
            Document.is_deleted.is_(False),
        )
        .count()
    )
    return {
        "drive": {"folders": drive_folders, "documents": drive_docs},
        "dropbox": {"folders": dropbox_folders, "documents": dropbox_docs},
        "onedrive": {"folders": onedrive_folders, "documents": onedrive_docs},
    }


@router.get("/cloud-sources/status")
def cloud_source_status(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    counts = _counts(db, user)
    providers = []
    for name in PROVIDERS:
        info = get_provider(name, db, user).getAccountInfo()
        info.update(counts[name])
        providers.append(info)
    return {"providers": providers}


@router.get("/cloud-sources/browse")
def browse_cloud_source(
    provider: str = Query(...),
    folder_id: str = Query(default=""),
    access_mode: str = Query(default="oauth"),
    public_url: Optional[str] = Query(default=None),
    search: str = Query(default="", max_length=200),
    sort: str = Query(default="name"),
    file_type: str = Query(default="all"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=40, ge=1, le=100),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if provider not in PROVIDERS:
        raise ValidationException("Unsupported cloud provider")
    if access_mode not in {"oauth", "public"}:
        raise ValidationException("Import method must be oauth or public")

    resolved_url = public_url
    root_id = folder_id
    if access_mode == "public":
        if not public_url:
            raise ValidationException("A public folder link is required")
        try:
            detected, normalized = validate_public_url(public_url)
        except CloudProviderError as exc:
            _raise_cloud(exc)
        if detected != provider:
            raise ValidationException("That link does not match the selected provider")
        resolved_url = normalized if provider != "drive" else public_url
        if not root_id:
            root_id = normalized if provider == "drive" else ""

    adapter = get_provider(provider, db, user)
    try:
        items = adapter.getFolderContents(
            root_id,
            access_mode=access_mode,
            public_url=resolved_url if provider != "drive" else public_url,
        )
        label = adapter.folder_label(
            root_id,
            access_mode=access_mode,
            public_url=resolved_url if provider != "drive" else public_url,
        )
    except CloudProviderError as exc:
        _raise_cloud(exc)

    needle = search.strip().lower()
    if needle:
        items = [item for item in items if needle in (item.get("name") or "").lower()]
    if file_type == "pdf":
        items = [item for item in items if item.get("is_folder") or item.get("is_pdf")]
    elif file_type == "folders":
        items = [item for item in items if item.get("is_folder")]

    reverse = sort.endswith("_desc")
    key_name = sort.replace("_desc", "")
    if key_name == "modified":
        items.sort(key=lambda item: item.get("modified_at") or "", reverse=reverse or sort == "modified")
        if sort == "modified":
            items.sort(key=lambda item: item.get("modified_at") or "", reverse=True)
    elif key_name == "size":
        items.sort(key=lambda item: item.get("size") or 0, reverse=reverse or sort == "size_desc")
    else:
        items.sort(key=lambda item: (not item.get("is_folder"), (item.get("name") or "").lower()), reverse=reverse)

    total = len(items)
    start = (page - 1) * page_size
    page_items = items[start : start + page_size]

    # Annotate import state without exposing tokens.
    for item in page_items:
        if not item.get("is_pdf"):
            continue
        existing = cloud_import._find_existing(db, user, provider, item["file_id"])
        item["document_id"] = str(existing.id) if existing and not existing.is_deleted else None
        item["document_status"] = existing.status if existing and not existing.is_deleted else None
        item["imported"] = bool(item["document_id"])

    return {
        "provider": provider,
        "access_mode": access_mode,
        "folder_id": root_id or label.get("id") or "",
        "folder_name": label.get("name") or "",
        "items": page_items,
        "page": page,
        "page_size": page_size,
        "total": total,
        "has_more": start + page_size < total,
    }


@router.post("/cloud-sources/public-link")
def inspect_public_link(
    payload: PublicLinkRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        provider, normalized = validate_public_url(payload.url)
    except CloudProviderError as exc:
        _raise_cloud(exc)
    if payload.provider and payload.provider != provider:
        raise ValidationException("That link belongs to a different cloud provider")

    folder_id = normalized if provider == "drive" else ""
    adapter = get_provider(provider, db, user)
    try:
        label = adapter.folder_label(
            folder_id,
            access_mode="public",
            public_url=payload.url if provider == "drive" else normalized,
        )
        items = adapter.getFolderContents(
            folder_id,
            access_mode="public",
            public_url=payload.url if provider == "drive" else normalized,
        )
    except CloudProviderError as exc:
        _raise_cloud(exc)

    return {
        "provider": provider,
        "access_mode": "public",
        "folder_id": folder_id,
        "folder_name": label.get("name") or "",
        "public_url": payload.url.strip() if provider == "drive" else normalized,
        "item_count": len(items),
        "pdf_count": sum(1 for item in items if item.get("is_pdf")),
        "folder_count": sum(1 for item in items if item.get("is_folder")),
    }


@router.get("/cloud-sources/preview-meta")
def preview_cloud_file_meta(
    provider: str = Query(...),
    file_id: str = Query(..., min_length=1, max_length=512),
    access_mode: str = Query(default="oauth"),
    public_url: Optional[str] = Query(default=None),
    path: Optional[str] = Query(default=None),
    name: Optional[str] = Query(default=None),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if provider not in PROVIDERS:
        raise ValidationException("Unsupported cloud provider")
    try:
        _data, meta = cloud_import.preview_bytes(
            db,
            user,
            provider=provider,
            file_id=file_id,
            access_mode=access_mode,
            public_url=public_url,
            path=path,
            name=name,
        )
    except CloudProviderError as exc:
        _raise_cloud(exc)
    return {
        "name": meta.get("name") or name,
        "size": meta.get("size"),
        "page_count": meta.get("page_count"),
        "modified_at": meta.get("modified_at"),
        "mime_type": "application/pdf",
    }


@router.get("/cloud-sources/preview")
def preview_cloud_file(
    provider: str = Query(...),
    file_id: str = Query(..., min_length=1, max_length=512),
    access_mode: str = Query(default="oauth"),
    public_url: Optional[str] = Query(default=None),
    path: Optional[str] = Query(default=None),
    name: Optional[str] = Query(default=None),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if provider not in PROVIDERS:
        raise ValidationException("Unsupported cloud provider")
    try:
        data, meta = cloud_import.preview_bytes(
            db,
            user,
            provider=provider,
            file_id=file_id,
            access_mode=access_mode,
            public_url=public_url,
            path=path,
            name=name,
        )
    except CloudProviderError as exc:
        _raise_cloud(exc)
    except Exception:
        logger.exception("Cloud preview failed for %s file", provider)
        raise AppException("PREVIEW_FAILED", "Could not load a preview for this PDF.", 502)

    filename = meta.get("name") or name or "preview.pdf"
    headers = {
        "Content-Disposition": f"inline; filename*=UTF-8''{quote(filename)}",
        "X-Cloud-Filename": quote(filename),
        "X-Cloud-Size": str(meta.get("size") or len(data)),
        "X-Cloud-Pages": str(meta.get("page_count") or ""),
        "X-Cloud-Modified": str(meta.get("modified_at") or ""),
        "Cache-Control": "private, max-age=60",
    }
    return Response(content=data, media_type="application/pdf", headers=headers)


@router.post("/cloud-sources/import", status_code=status.HTTP_202_ACCEPTED)
def import_cloud_files(
    payload: ImportRequest,
    background_tasks: BackgroundTasks,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if payload.provider not in PROVIDERS:
        raise ValidationException("Unsupported cloud provider")
    if payload.access_mode not in {"oauth", "public"}:
        raise ValidationException("Import method must be oauth or public")
    public_url = payload.public_url
    if payload.access_mode == "public":
        if not public_url:
            raise ValidationException("A public folder link is required")
        try:
            detected, normalized = validate_public_url(public_url)
        except CloudProviderError as exc:
            _raise_cloud(exc)
        if detected != payload.provider:
            raise ValidationException("That link does not match the selected provider")
        if payload.provider != "drive":
            public_url = normalized

    return cloud_import.import_selected(
        db,
        user,
        provider=payload.provider,
        access_mode=payload.access_mode,
        files=[item.model_dump() for item in payload.files],
        folder_id=payload.folder_id,
        folder_name=payload.folder_name,
        public_url=public_url,
        retry_failed=payload.retry_failed,
        background_tasks=background_tasks,
    )


@router.post("/cloud-sources/import/status")
def cloud_import_status(
    payload: StatusRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return {"documents": cloud_import.import_status(db, user, payload.document_ids)}


@router.post("/cloud-sources/import/retry")
def retry_cloud_import(
    payload: RetryRequest,
    background_tasks: BackgroundTasks,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return {
        "results": cloud_import.retry_failed(
            db, user, payload.document_ids, background_tasks=background_tasks
        )
    }


@router.get("/cloud-sources/connections")
def list_cloud_connections(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    onedrive = (
        db.query(OneDriveConnection)
        .filter(OneDriveConnection.user_id == user.id)
        .order_by(OneDriveConnection.created_at.desc())
        .all()
    )
    return {
        "onedrive": [
            {
                "id": str(row.id),
                "provider": "onedrive",
                "name": row.folder_name or row.remote_folder_id,
                "access_mode": row.connection_kind,
                "sync_status": row.sync_status,
                "last_error": row.last_error,
                "last_synced_at": row.last_synced_at.isoformat() if row.last_synced_at else None,
                "folder_url": row.folder_url,
                "document_count": (
                    db.query(Document)
                    .filter(
                        Document.user_id == user.id,
                        Document.external_folder_id == row.remote_folder_id,
                        Document.source_type.in_(ONEDRIVE_SOURCE_TYPES),
                        Document.is_deleted.is_(False),
                    )
                    .count()
                ),
            }
            for row in onedrive
        ]
    }


@router.delete("/cloud-sources/onedrive/connections/{connection_id}")
def remove_onedrive_connection(
    connection_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    connection = (
        db.query(OneDriveConnection)
        .filter(
            OneDriveConnection.id == connection_id,
            OneDriveConnection.user_id == user.id,
        )
        .first()
    )
    if not connection:
        raise AppException("ONEDRIVE_NOT_FOUND", "OneDrive source not found", 404)
    db.delete(connection)
    db.commit()
    return {"removed": True, "id": connection_id}


@router.get("/onedrive/status")
def onedrive_status(user: User = Depends(get_current_user)):
    return {
        "connected": bool(user.onedrive_refresh_token),
        "configured": od.is_configured(),
        "display_name": user.onedrive_display_name,
        "email": user.onedrive_email,
        "account_id": user.onedrive_account_id,
        "oauth": od.oauth_public_config(),
    }


@router.get("/onedrive/connect")
def connect_onedrive(user: User = Depends(get_current_user)):
    try:
        auth_url = od.build_authorize_url(_create_state(user.id))
    except OneDriveNotConfigured as exc:
        raise AppException("ONEDRIVE_NOT_CONFIGURED", str(exc), 503) from exc
    return {"auth_url": auth_url, "oauth": od.oauth_public_config()}


@router.get("/auth/onedrive/callback", include_in_schema=False)
def onedrive_callback(
    code: str | None = Query(default=None),
    state: str | None = Query(default=None),
    error: str | None = Query(default=None),
    error_description: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    if error:
        message = map_oauth_error(error, error_description)
        logger.warning(
            "OneDrive OAuth callback error code=%s has_description=%s",
            error,
            bool(error_description),
        )
        return _callback_page("OneDrive not connected", message, False)
    if not code or not state:
        return _callback_page(
            "OneDrive not connected",
            "Missing OneDrive OAuth callback data.",
            False,
        )
    user_id = _decode_state(state)
    if not user_id:
        return _callback_page(
            "OneDrive not connected",
            "Invalid or expired OneDrive OAuth state.",
            False,
        )
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        return _callback_page("OneDrive not connected", "User not found.", False)

    try:
        tokens = od.exchange_code(code)
    except OneDriveError as exc:
        logger.warning("OneDrive OAuth exchange failed: %s", exc)
        return _callback_page("OneDrive not connected", str(exc), False)

    refresh_token = tokens.get("refresh_token")
    if not refresh_token:
        return _callback_page(
            "OneDrive not connected",
            "Microsoft did not return a refresh token. Approve offline_access and try again.",
            False,
        )
    access_token = tokens.get("access_token")
    user.onedrive_refresh_token = refresh_token
    user.onedrive_access_token = access_token
    user.onedrive_token_expires_at = datetime.now(timezone.utc) + timedelta(
        seconds=int(tokens.get("expires_in") or 3600)
    )
    drive_warning = None
    if access_token:
        try:
            profile = od.get_profile(access_token)
            user.onedrive_account_id = profile.get("id")
            user.onedrive_display_name = profile.get("displayName")
            user.onedrive_email = profile.get("mail") or profile.get("userPrincipalName")
        except OneDriveError as exc:
            logger.info("Could not fetch OneDrive profile: %s", exc)
        probe = od.probe_drive_access(access_token)
        if not probe.get("ok"):
            drive_warning = str(probe.get("error") or "OneDrive drive probe failed")
            logger.warning("OneDrive connected but drive probe failed: %s", drive_warning)
    db.commit()
    if drive_warning:
        # Tokens are saved; surface the Graph/license issue without failing OAuth.
        return _callback_page(
            "OneDrive connected with limited access",
            drive_warning,
            True,
        )
    return _callback_page(
        "OneDrive connected",
        "Read-only OneDrive access was granted successfully.",
        True,
    )


@router.delete("/onedrive/disconnect")
def disconnect_onedrive(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    user.onedrive_refresh_token = None
    user.onedrive_access_token = None
    user.onedrive_token_expires_at = None
    user.onedrive_account_id = None
    user.onedrive_display_name = None
    user.onedrive_email = None
    db.query(OneDriveConnection).filter(
        OneDriveConnection.user_id == user.id,
        OneDriveConnection.connection_kind == "oauth",
    ).update(
        {
            "sync_status": "failed",
            "last_error": "OneDrive disconnected — reconnect to browse",
            "updated_at": datetime.now(timezone.utc),
        },
        synchronize_session=False,
    )
    db.commit()
    return {"connected": False, "configured": od.is_configured()}
