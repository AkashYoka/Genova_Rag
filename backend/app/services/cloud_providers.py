"""Unified cloud document providers for Drive, Dropbox, and OneDrive.

Each adapter returns the same normalized item shape used by the folder browser
and the selected-file importer. Provider tokens never leave the server.
"""
from __future__ import annotations

import logging
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import User
from app.services import dropbox_client as dbx
from app.services import dropbox_sync
from app.services import drive_sync
from app.services import onedrive_client as od
from app.services.drive_public import (
    DriveAccessError,
    DriveInvalidFolder,
    DriveNetworkError,
    DriveNotFound,
    DrivePermissionDenied,
    download_public_file,
    fetch_public_folder_metadata,
    fetch_public_folder_page,
    parse_public_folder_entries,
)
from app.services.dropbox_client import (
    DropboxAuthError,
    DropboxError,
    DropboxInvalidLink,
    DropboxNetworkError,
    DropboxNotFound,
    DropboxPermissionDenied,
)
from app.services.onedrive_client import (
    OneDriveAuthError,
    OneDriveError,
    OneDriveInvalidLink,
    OneDriveNetworkError,
    OneDriveNotConfigured,
    OneDriveNotFound,
    OneDrivePermissionDenied,
)

logger = logging.getLogger(__name__)
settings = get_settings()

PROVIDERS = ("drive", "dropbox", "onedrive")


class CloudProviderError(Exception):
    def __init__(self, message: str, status_code: int = 400, code: str = "CLOUD_ERROR"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(value: Optional[datetime]) -> Optional[datetime]:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _item(
    *,
    provider: str,
    file_id: str,
    name: str,
    mime_type: str,
    size: Optional[int] = None,
    modified_at: Optional[str] = None,
    folder_id: Optional[str] = None,
    is_folder: bool = False,
    is_pdf: bool = False,
    path: Optional[str] = None,
    page_count: Optional[int] = None,
) -> dict[str, Any]:
    return {
        "provider": provider,
        "file_id": file_id,
        "name": name,
        "mime_type": mime_type,
        "size": size,
        "modified_at": modified_at or None,
        "folder_id": folder_id,
        "is_folder": is_folder,
        "is_pdf": is_pdf,
        "path": path,
        "page_count": page_count,
    }


def detect_provider(url: str) -> str:
    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").lower()
    if host in {"drive.google.com", "docs.google.com"}:
        return "drive"
    if host in dbx.ALLOWED_SHARED_LINK_HOSTS or host.endswith(".dropbox.com"):
        return "dropbox"
    if od.is_onedrive_host(host):
        return "onedrive"
    raise CloudProviderError(
        "Could not detect a supported cloud provider from that link.",
        400,
        "UNSUPPORTED_LINK",
    )


def validate_public_url(url: str) -> tuple[str, str]:
    raw = (url or "").strip()
    if not raw:
        raise CloudProviderError("Paste a public folder link.", 400, "INVALID_LINK")
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        raise CloudProviderError(
            "Links must start with http:// or https://.",
            400,
            "INVALID_LINK",
        )
    if parsed.username or parsed.password:
        raise CloudProviderError(
            "Links must not include credentials.",
            400,
            "INVALID_LINK",
        )
    host = (parsed.hostname or "").lower()
    if not host or host in {"localhost", "127.0.0.1"} or host.endswith(".local"):
        raise CloudProviderError("That link host is not allowed.", 400, "INVALID_LINK")
    # Literal private IPs are rejected before any outbound request.
    if host.replace(".", "").isdigit() or ":" in host:
        raise CloudProviderError("That link host is not allowed.", 400, "INVALID_LINK")

    provider = detect_provider(raw)
    if provider == "drive":
        try:
            folder_id = drive_sync.extract_folder_id(raw)
        except ValueError as exc:
            raise CloudProviderError(str(exc), 400, "INVALID_LINK") from exc
        return provider, folder_id
    if provider == "dropbox":
        try:
            return provider, dbx.normalize_shared_link(raw)
        except DropboxInvalidLink as exc:
            raise CloudProviderError(str(exc), 400, "INVALID_LINK") from exc
    try:
        return provider, od.normalize_share_link(raw)
    except OneDriveInvalidLink as exc:
        raise CloudProviderError(str(exc), 400, "INVALID_LINK") from exc


class CloudDocumentProvider:
    name = ""

    def __init__(self, db: Session, user: User):
        self.db = db
        self.user = user

    def authenticate(self) -> None:
        raise NotImplementedError

    def disconnect(self) -> None:
        raise NotImplementedError

    def getAccountInfo(self) -> dict[str, Any]:
        raise NotImplementedError

    def listFolders(self, folder_id: str = "", **kwargs: Any) -> list[dict[str, Any]]:
        return [item for item in self.getFolderContents(folder_id, **kwargs) if item["is_folder"]]

    def listFiles(self, folder_id: str = "", **kwargs: Any) -> list[dict[str, Any]]:
        return [item for item in self.getFolderContents(folder_id, **kwargs) if item["is_pdf"]]

    def getFolderContents(self, folder_id: str = "", **kwargs: Any) -> list[dict[str, Any]]:
        raise NotImplementedError

    def getFileMetadata(self, file_id: str, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError

    def getFileContent(self, file_id: str, **kwargs: Any) -> bytes:
        raise NotImplementedError

    def getPreviewUrl(self, file_id: str, **kwargs: Any) -> Optional[str]:
        """Providers stream through the backend; no tokenized URL is returned."""
        return None

    def refreshAuthentication(self) -> None:
        raise NotImplementedError

    def folder_label(self, folder_id: str = "", **kwargs: Any) -> dict[str, Any]:
        return {"id": folder_id or "root", "name": self.name}


class GoogleDriveProvider(CloudDocumentProvider):
    name = "drive"

    def authenticate(self) -> None:
        if not self.user.google_refresh_token:
            raise CloudProviderError(
                "Connect Google Drive to browse this account.",
                403,
                "DRIVE_OAUTH_REQUIRED",
            )

    def disconnect(self) -> None:
        self.user.google_refresh_token = None
        self.db.commit()

    def refreshAuthentication(self) -> None:
        self.authenticate()
        try:
            drive_sync.build_user_drive_credentials(self.user)
        except Exception as exc:
            message = str(exc).lower()
            if "invalid_grant" in message or "revoked" in message:
                raise CloudProviderError(
                    "Google Drive access was revoked. Disconnect and reconnect Drive.",
                    401,
                    "DRIVE_AUTH_REVOKED",
                ) from exc
            raise CloudProviderError(
                "Could not refresh Google Drive access. Reconnect Drive and try again.",
                401,
                "DRIVE_AUTH_REVOKED",
            ) from exc

    def getAccountInfo(self) -> dict[str, Any]:
        connected = bool(self.user.google_refresh_token)
        return {
            "provider": "drive",
            "connected": connected,
            "configured": bool(settings.GOOGLE_CLIENT_ID and settings.GOOGLE_CLIENT_SECRET),
            "display_name": None,
            "email": None,
            "account_id": None,
        }

    def _service(self):
        self.refreshAuthentication()
        return drive_sync._build_drive_service_for_user(self.user)

    def folder_label(self, folder_id: str = "", **kwargs: Any) -> dict[str, Any]:
        access_mode = kwargs.get("access_mode") or "oauth"
        target = folder_id or ("root" if access_mode != "public" else "")
        try:
            if access_mode == "public":
                meta = fetch_public_folder_metadata(target)
                return {"id": target, "name": meta.get("name") or "Drive folder"}
            service = self._service()
            if target == "root":
                meta = service.files().get(fileId="root", fields="id, name").execute()
                return {"id": meta.get("id") or "root", "name": meta.get("name") or "My Drive"}
            meta = drive_sync.fetch_folder_metadata(service, target)
            return {"id": target, "name": meta.get("name") or "Drive folder"}
        except DrivePermissionDenied as exc:
            raise CloudProviderError(str(exc), 403, "DRIVE_PERMISSION_DENIED") from exc
        except DriveNotFound as exc:
            raise CloudProviderError(str(exc), 404, "DRIVE_NOT_FOUND") from exc
        except DriveInvalidFolder as exc:
            raise CloudProviderError(str(exc), 400, "INVALID_LINK") from exc
        except DriveNetworkError as exc:
            raise CloudProviderError(str(exc), 502, "DRIVE_NETWORK_ERROR") from exc
        except CloudProviderError:
            raise
        except Exception as exc:
            logger.warning("Drive folder metadata failed: %s", type(exc).__name__)
            return {"id": target or "root", "name": "Google Drive"}

    def getFolderContents(self, folder_id: str = "", **kwargs: Any) -> list[dict[str, Any]]:
        access_mode = kwargs.get("access_mode") or "oauth"
        parent = folder_id or ("root" if access_mode != "public" else "")
        if access_mode == "public":
            if not parent:
                raise CloudProviderError("A public Drive folder is required.", 400, "INVALID_LINK")
            try:
                entries = parse_public_folder_entries(fetch_public_folder_page(parent))
            except DrivePermissionDenied as exc:
                raise CloudProviderError(
                    str(exc) or "This Drive folder is private. Connect Google Drive to access it.",
                    403,
                    "DRIVE_PERMISSION_DENIED",
                ) from exc
            except DriveNotFound as exc:
                raise CloudProviderError(str(exc), 404, "DRIVE_NOT_FOUND") from exc
            except DriveNetworkError as exc:
                raise CloudProviderError(str(exc), 502, "DRIVE_NETWORK_ERROR") from exc
            except DriveAccessError as exc:
                raise CloudProviderError(str(exc), 400, "DRIVE_ERROR") from exc
            rows = []
            for entry in entries:
                is_folder = entry.get("mimeType") == drive_sync.FOLDER_MIME_TYPE
                is_pdf = entry.get("mimeType") == drive_sync.PDF_MIME_TYPE
                if not is_folder and not is_pdf:
                    continue
                rows.append(
                    _item(
                        provider="drive",
                        file_id=entry["id"],
                        name=entry.get("name") or entry["id"],
                        mime_type=entry.get("mimeType") or "application/octet-stream",
                        folder_id=parent,
                        is_folder=is_folder,
                        is_pdf=is_pdf,
                    )
                )
            return rows

        service = self._service()
        try:
            children = drive_sync._list_children(service, parent)
        except Exception as exc:
            message = str(exc).lower()
            if "404" in message or "not found" in message:
                raise CloudProviderError("Google Drive folder not found.", 404, "DRIVE_NOT_FOUND") from exc
            if "403" in message or "permission" in message:
                raise CloudProviderError(
                    "You do not have permission to open this Drive folder.",
                    403,
                    "DRIVE_PERMISSION_DENIED",
                ) from exc
            raise CloudProviderError("Could not list that Drive folder.", 502, "DRIVE_ERROR") from exc

        rows = []
        for entry in children:
            mime = entry.get("mimeType") or ""
            is_folder = mime == drive_sync.FOLDER_MIME_TYPE
            is_pdf = mime == drive_sync.PDF_MIME_TYPE
            if not is_folder and not is_pdf:
                continue
            size = entry.get("size")
            rows.append(
                _item(
                    provider="drive",
                    file_id=entry["id"],
                    name=entry.get("name") or entry["id"],
                    mime_type=mime,
                    size=int(size) if size not in (None, "") else None,
                    modified_at=entry.get("modifiedTime"),
                    folder_id=parent,
                    is_folder=is_folder,
                    is_pdf=is_pdf,
                )
            )
        return rows

    def getFileMetadata(self, file_id: str, **kwargs: Any) -> dict[str, Any]:
        access_mode = kwargs.get("access_mode") or "oauth"
        if access_mode == "public":
            return _item(
                provider="drive",
                file_id=file_id,
                name=kwargs.get("name") or file_id,
                mime_type="application/pdf",
                is_pdf=True,
            )
        service = self._service()
        try:
            meta = (
                service.files()
                .get(
                    fileId=file_id,
                    fields="id, name, mimeType, size, modifiedTime, parents",
                    supportsAllDrives=True,
                )
                .execute()
            )
        except Exception as exc:
            raise CloudProviderError("Could not read that Drive file.", 404, "DRIVE_NOT_FOUND") from exc
        parents = meta.get("parents") or []
        size = meta.get("size")
        return _item(
            provider="drive",
            file_id=meta.get("id") or file_id,
            name=meta.get("name") or file_id,
            mime_type=meta.get("mimeType") or "application/octet-stream",
            size=int(size) if size not in (None, "") else None,
            modified_at=meta.get("modifiedTime"),
            folder_id=parents[0] if parents else None,
            is_pdf=meta.get("mimeType") == drive_sync.PDF_MIME_TYPE,
        )

    def getFileContent(self, file_id: str, **kwargs: Any) -> bytes:
        access_mode = kwargs.get("access_mode") or "oauth"
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            path = tmp.name
        try:
            if access_mode == "public":
                download_public_file(file_id, path)
            else:
                service = self._service()
                drive_sync._download_drive_file(service, file_id, path)
            data = Path(path).read_bytes()
        except DrivePermissionDenied as exc:
            raise CloudProviderError(str(exc), 403, "DRIVE_PERMISSION_DENIED") from exc
        except DriveNotFound as exc:
            raise CloudProviderError(str(exc), 404, "DRIVE_NOT_FOUND") from exc
        except DriveNetworkError as exc:
            raise CloudProviderError(str(exc), 502, "DRIVE_NETWORK_ERROR") from exc
        except CloudProviderError:
            raise
        except Exception as exc:
            raise CloudProviderError("Could not download that Drive file.", 502, "DRIVE_ERROR") from exc
        finally:
            Path(path).unlink(missing_ok=True)
        limit = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        if len(data) > limit:
            raise CloudProviderError(
                f"This PDF exceeds the {settings.MAX_UPLOAD_SIZE_MB} MB limit.",
                400,
                "FILE_TOO_LARGE",
            )
        return data


class DropboxProvider(CloudDocumentProvider):
    name = "dropbox"

    def authenticate(self) -> None:
        if not self.user.dropbox_refresh_token:
            raise CloudProviderError(
                "Connect Dropbox to browse this account.",
                403,
                "DROPBOX_OAUTH_REQUIRED",
            )

    def disconnect(self) -> None:
        self.user.dropbox_refresh_token = None
        self.user.dropbox_access_token = None
        self.user.dropbox_token_expires_at = None
        self.db.commit()

    def refreshAuthentication(self) -> str:
        self.authenticate()
        try:
            return dropbox_sync.get_user_access_token(self.db, self.user)
        except DropboxAuthError as exc:
            raise CloudProviderError(str(exc), 401, "DROPBOX_OAUTH_REQUIRED") from exc

    def getAccountInfo(self) -> dict[str, Any]:
        return {
            "provider": "dropbox",
            "connected": bool(self.user.dropbox_refresh_token),
            "configured": dbx.is_configured(),
            "display_name": self.user.dropbox_display_name,
            "email": None,
            "account_id": self.user.dropbox_account_id,
        }

    def folder_label(self, folder_id: str = "", **kwargs: Any) -> dict[str, Any]:
        access_mode = kwargs.get("access_mode") or "oauth"
        if access_mode == "public":
            return {"id": folder_id or "", "name": Path(folder_id).name or "Shared folder"}
        path = folder_id or ""
        return {"id": path, "name": Path(path).name or "Dropbox"}

    def getFolderContents(self, folder_id: str = "", **kwargs: Any) -> list[dict[str, Any]]:
        access_mode = kwargs.get("access_mode") or "oauth"
        public_url = kwargs.get("public_url")
        if access_mode == "public":
            return self._list_public(public_url or "", folder_id or "")

        token = self.refreshAuthentication()
        client = dbx.DropboxClient(token)
        target = folder_id or ""
        try:
            entries = client.list_folder(target, recursive=False)
        except DropboxPermissionDenied as exc:
            raise CloudProviderError(str(exc), 403, "DROPBOX_PERMISSION_DENIED") from exc
        except DropboxNotFound as exc:
            raise CloudProviderError(str(exc), 404, "DROPBOX_NOT_FOUND") from exc
        except DropboxAuthError as exc:
            raise CloudProviderError(str(exc), 401, "DROPBOX_OAUTH_REQUIRED") from exc
        except DropboxNetworkError as exc:
            raise CloudProviderError(str(exc), 502, "DROPBOX_NETWORK_ERROR") from exc
        except DropboxError as exc:
            raise CloudProviderError(str(exc), 502, "DROPBOX_ERROR") from exc

        rows = []
        for entry in entries:
            tag = entry.get(".tag")
            name = entry.get("name") or ""
            path = entry.get("path_display") or entry.get("path_lower") or ""
            if tag == "folder":
                rows.append(
                    _item(
                        provider="dropbox",
                        file_id=entry.get("id") or path,
                        name=name,
                        mime_type="application/vnd.dropbox.folder",
                        folder_id=target,
                        is_folder=True,
                        path=path,
                        modified_at=entry.get("server_modified"),
                    )
                )
            elif tag == "file" and name.lower().endswith(".pdf"):
                rows.append(
                    _item(
                        provider="dropbox",
                        file_id=entry.get("id") or path,
                        name=name,
                        mime_type="application/pdf",
                        size=entry.get("size"),
                        modified_at=entry.get("server_modified"),
                        folder_id=target,
                        is_pdf=True,
                        path=path,
                    )
                )
        return rows

    def _list_public(self, public_url: str, folder_path: str) -> list[dict[str, Any]]:
        try:
            normalized = dbx.normalize_shared_link(public_url)
        except DropboxInvalidLink as exc:
            raise CloudProviderError(str(exc), 400, "INVALID_LINK") from exc

        token = dropbox_sync._link_access_token(self.db, self.user)
        if token:
            client = dbx.DropboxClient(token)
            try:
                entries = client.list_folder(
                    folder_path or "",
                    shared_link=normalized,
                    recursive=False,
                )
            except DropboxPermissionDenied as exc:
                raise CloudProviderError(
                    str(exc) or "This Dropbox link is private. Connect Dropbox to access it.",
                    403,
                    "DROPBOX_PERMISSION_DENIED",
                ) from exc
            except DropboxNotFound as exc:
                raise CloudProviderError(
                    "This Dropbox link was not found or has expired.",
                    404,
                    "DROPBOX_NOT_FOUND",
                ) from exc
            except DropboxError as exc:
                logger.info("Dropbox shared-link listing fell back to public download: %s", exc)
            else:
                rows = []
                for entry in entries:
                    tag = entry.get(".tag")
                    name = entry.get("name") or ""
                    child_path = dropbox_sync._join_path(folder_path or "", name)
                    if tag == "folder":
                        rows.append(
                            _item(
                                provider="dropbox",
                                file_id=entry.get("id") or child_path,
                                name=name,
                                mime_type="application/vnd.dropbox.folder",
                                folder_id=folder_path or "",
                                is_folder=True,
                                path=child_path,
                            )
                        )
                    elif tag == "file" and name.lower().endswith(".pdf"):
                        rows.append(
                            _item(
                                provider="dropbox",
                                file_id=entry.get("id") or child_path,
                                name=name,
                                mime_type="application/pdf",
                                size=entry.get("size"),
                                modified_at=entry.get("server_modified"),
                                folder_id=folder_path or "",
                                is_pdf=True,
                                path=child_path,
                            )
                        )
                return rows

        # Public archive fallback lists PDFs only; nested folders are flattened.
        try:
            filename, data, content_type = dbx.download_public_shared_link(normalized)
        except DropboxPermissionDenied as exc:
            raise CloudProviderError(
                str(exc) or "This Dropbox link is private. Connect Dropbox to access it.",
                403,
                "DROPBOX_PERMISSION_DENIED",
            ) from exc
        except DropboxNotFound as exc:
            raise CloudProviderError(
                "This Dropbox link was not found or has expired.",
                404,
                "DROPBOX_NOT_FOUND",
            ) from exc
        except DropboxError as exc:
            raise CloudProviderError(str(exc), 502, "DROPBOX_ERROR") from exc

        from app.models import DropboxConnection

        fake = DropboxConnection(remote_folder_id=dbx.shared_link_key(normalized))
        files, _buffer = dropbox_sync._pdfs_from_archive(
            filename=filename,
            data=data,
            content_type=content_type,
            connection=fake,
        )
        return [
            _item(
                provider="dropbox",
                file_id=entry["id"],
                name=entry["name"],
                mime_type="application/pdf",
                size=entry.get("size"),
                folder_id="",
                is_pdf=True,
                path=entry.get("path"),
            )
            for entry in files
        ]

    def getFileMetadata(self, file_id: str, **kwargs: Any) -> dict[str, Any]:
        return _item(
            provider="dropbox",
            file_id=file_id,
            name=kwargs.get("name") or file_id,
            mime_type="application/pdf",
            is_pdf=True,
            path=kwargs.get("path"),
        )

    def getFileContent(self, file_id: str, **kwargs: Any) -> bytes:
        access_mode = kwargs.get("access_mode") or "oauth"
        path = kwargs.get("path") or file_id
        limit = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        try:
            if access_mode == "public":
                public_url = kwargs.get("public_url") or ""
                normalized = dbx.normalize_shared_link(public_url)
                token = dropbox_sync._link_access_token(self.db, self.user)
                if token:
                    try:
                        data = dbx.DropboxClient(token).download_shared_link(
                            normalized, path=kwargs.get("path") or None
                        )
                    except DropboxError:
                        data = self._public_archive_bytes(normalized, file_id, kwargs)
                else:
                    data = self._public_archive_bytes(normalized, file_id, kwargs)
            else:
                token = self.refreshAuthentication()
                data = dbx.DropboxClient(token).download(path)
        except CloudProviderError:
            raise
        except DropboxPermissionDenied as exc:
            raise CloudProviderError(str(exc), 403, "DROPBOX_PERMISSION_DENIED") from exc
        except DropboxNotFound as exc:
            raise CloudProviderError(str(exc), 404, "DROPBOX_NOT_FOUND") from exc
        except DropboxAuthError as exc:
            raise CloudProviderError(str(exc), 401, "DROPBOX_OAUTH_REQUIRED") from exc
        except DropboxError as exc:
            raise CloudProviderError(str(exc), 502, "DROPBOX_ERROR") from exc
        if len(data) > limit:
            raise CloudProviderError(
                f"This PDF exceeds the {settings.MAX_UPLOAD_SIZE_MB} MB limit.",
                400,
                "FILE_TOO_LARGE",
            )
        return data

    def _public_archive_bytes(
        self, normalized: str, file_id: str, kwargs: dict[str, Any]
    ) -> bytes:
        filename, data, content_type = dbx.download_public_shared_link(normalized)
        from app.models import DropboxConnection

        fake = DropboxConnection(remote_folder_id=dbx.shared_link_key(normalized))
        files, _buffer = dropbox_sync._pdfs_from_archive(
            filename=filename,
            data=data,
            content_type=content_type,
            connection=fake,
        )
        wanted_id = file_id
        wanted_path = kwargs.get("path")
        wanted_name = kwargs.get("name")
        match = None
        for entry in files:
            if wanted_id and entry.get("id") == wanted_id:
                match = entry
                break
            if wanted_path and entry.get("path") == wanted_path:
                match = entry
                break
            if wanted_name and entry.get("name") == wanted_name:
                match = entry
                break
        if match is None and len(files) == 1:
            match = files[0]
        if match is None:
            raise CloudProviderError("That PDF is not in the shared Dropbox folder.", 404, "DROPBOX_NOT_FOUND")
        return dropbox_sync._bytes_from_public_archive(data, content_type, match)


class OneDriveProvider(CloudDocumentProvider):
    name = "onedrive"

    def authenticate(self) -> None:
        if not self.user.onedrive_refresh_token:
            raise CloudProviderError(
                "Connect OneDrive to browse this account.",
                403,
                "ONEDRIVE_OAUTH_REQUIRED",
            )

    def disconnect(self) -> None:
        self.user.onedrive_refresh_token = None
        self.user.onedrive_access_token = None
        self.user.onedrive_token_expires_at = None
        self.user.onedrive_account_id = None
        self.user.onedrive_display_name = None
        self.user.onedrive_email = None
        self.db.commit()

    def refreshAuthentication(self) -> str:
        self.authenticate()
        expires_at = _as_utc(self.user.onedrive_token_expires_at)
        if (
            self.user.onedrive_access_token
            and expires_at
            and expires_at > _now() + timedelta(minutes=2)
        ):
            return self.user.onedrive_access_token
        try:
            data = od.refresh_access_token(self.user.onedrive_refresh_token)
        except OneDriveAuthError as exc:
            raise CloudProviderError(str(exc), 401, "ONEDRIVE_AUTH_REVOKED") from exc
        except OneDriveNotConfigured as exc:
            raise CloudProviderError(str(exc), 503, "ONEDRIVE_NOT_CONFIGURED") from exc
        except OneDriveError as exc:
            raise CloudProviderError(str(exc), 502, "ONEDRIVE_ERROR") from exc
        access_token = data.get("access_token")
        if not access_token:
            raise CloudProviderError(
                "Microsoft did not return an access token. Reconnect OneDrive.",
                401,
                "ONEDRIVE_AUTH_REVOKED",
            )
        self.user.onedrive_access_token = access_token
        if data.get("refresh_token"):
            self.user.onedrive_refresh_token = data["refresh_token"]
        self.user.onedrive_token_expires_at = _now() + timedelta(
            seconds=int(data.get("expires_in") or 3600)
        )
        self.db.commit()
        return access_token

    def getAccountInfo(self) -> dict[str, Any]:
        return {
            "provider": "onedrive",
            "connected": bool(self.user.onedrive_refresh_token),
            "configured": od.is_configured(),
            "display_name": self.user.onedrive_display_name,
            "email": self.user.onedrive_email,
            "account_id": self.user.onedrive_account_id,
        }

    def folder_label(self, folder_id: str = "", **kwargs: Any) -> dict[str, Any]:
        access_mode = kwargs.get("access_mode") or "oauth"
        try:
            if access_mode == "public":
                meta = self._public_item(kwargs.get("public_url") or "", folder_id or "")
            else:
                token = self.refreshAuthentication()
                meta = od.graph_item(token, folder_id or "root")
            return {"id": meta.get("id") or folder_id or "root", "name": meta.get("name") or "OneDrive"}
        except CloudProviderError:
            raise
        except OneDriveError:
            return {"id": folder_id or "root", "name": "OneDrive"}

    def _public_token(self) -> tuple[Optional[str], bool]:
        if self.user.onedrive_refresh_token:
            return self.refreshAuthentication(), False
        return None, True

    def _public_item(self, public_url: str, folder_id: str) -> dict[str, Any]:
        token, anonymous = self._public_token()
        try:
            return od.graph_item(
                token,
                folder_id or "",
                share_url=public_url,
                anonymous=anonymous,
            )
        except (OneDriveAuthError, OneDrivePermissionDenied) as exc:
            if anonymous:
                raise CloudProviderError(
                    "This OneDrive folder is private. Connect OneDrive to access it.",
                    403,
                    "ONEDRIVE_PERMISSION_DENIED",
                ) from exc
            raise CloudProviderError(str(exc), 403, "ONEDRIVE_PERMISSION_DENIED") from exc
        except OneDriveNotFound as exc:
            raise CloudProviderError(
                "This OneDrive link was not found, expired, or was revoked.",
                404,
                "ONEDRIVE_NOT_FOUND",
            ) from exc

    def getFolderContents(self, folder_id: str = "", **kwargs: Any) -> list[dict[str, Any]]:
        access_mode = kwargs.get("access_mode") or "oauth"
        try:
            if access_mode == "public":
                public_url = kwargs.get("public_url") or ""
                token, anonymous = self._public_token()
                children = od.graph_list_children(
                    token,
                    item_id=folder_id or None,
                    share_url=public_url,
                    anonymous=anonymous,
                )
            else:
                token = self.refreshAuthentication()
                children = od.graph_list_children(token, item_id=folder_id or "root")
        except CloudProviderError:
            raise
        except (OneDriveAuthError, OneDrivePermissionDenied) as exc:
            if access_mode == "public" and not self.user.onedrive_refresh_token:
                raise CloudProviderError(
                    "This OneDrive folder is private. Connect OneDrive to access it.",
                    403,
                    "ONEDRIVE_PERMISSION_DENIED",
                ) from exc
            raise CloudProviderError(str(exc), 403, "ONEDRIVE_PERMISSION_DENIED") from exc
        except OneDriveNotFound as exc:
            raise CloudProviderError(str(exc), 404, "ONEDRIVE_NOT_FOUND") from exc
        except OneDriveNetworkError as exc:
            raise CloudProviderError(str(exc), 502, "ONEDRIVE_NETWORK_ERROR") from exc
        except OneDriveNotConfigured as exc:
            raise CloudProviderError(str(exc), 503, "ONEDRIVE_NOT_CONFIGURED") from exc
        except OneDriveError as exc:
            raise CloudProviderError(str(exc), 502, "ONEDRIVE_ERROR") from exc

        rows = []
        for entry in children:
            name = entry.get("name") or ""
            is_folder = "folder" in entry
            mime = ((entry.get("file") or {}).get("mimeType")) or (
                "application/vnd.onedrive.folder" if is_folder else "application/octet-stream"
            )
            is_pdf = (not is_folder) and (
                mime == "application/pdf" or name.lower().endswith(".pdf")
            )
            if not is_folder and not is_pdf:
                continue
            rows.append(
                _item(
                    provider="onedrive",
                    file_id=entry.get("id") or name,
                    name=name,
                    mime_type="application/pdf" if is_pdf else mime,
                    size=entry.get("size"),
                    modified_at=entry.get("lastModifiedDateTime"),
                    folder_id=folder_id or "root",
                    is_folder=is_folder,
                    is_pdf=is_pdf,
                )
            )
        return rows

    def getFileMetadata(self, file_id: str, **kwargs: Any) -> dict[str, Any]:
        access_mode = kwargs.get("access_mode") or "oauth"
        try:
            if access_mode == "public":
                meta = self._public_item(kwargs.get("public_url") or "", file_id)
            else:
                token = self.refreshAuthentication()
                meta = od.graph_item(token, file_id)
        except OneDriveError as exc:
            raise CloudProviderError(str(exc), 404, "ONEDRIVE_NOT_FOUND") from exc
        mime = ((meta.get("file") or {}).get("mimeType")) or "application/octet-stream"
        return _item(
            provider="onedrive",
            file_id=meta.get("id") or file_id,
            name=meta.get("name") or file_id,
            mime_type=mime,
            size=meta.get("size"),
            modified_at=meta.get("lastModifiedDateTime"),
            folder_id=(meta.get("parentReference") or {}).get("id"),
            is_pdf=mime == "application/pdf" or str(meta.get("name") or "").lower().endswith(".pdf"),
            is_folder="folder" in meta,
        )

    def getFileContent(self, file_id: str, **kwargs: Any) -> bytes:
        access_mode = kwargs.get("access_mode") or "oauth"
        limit = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        try:
            if access_mode == "public":
                token, anonymous = self._public_token()
                data = od.download_item(
                    token,
                    file_id,
                    share_url=kwargs.get("public_url"),
                    anonymous=anonymous,
                    max_bytes=limit,
                )
            else:
                token = self.refreshAuthentication()
                data = od.download_item(token, file_id, max_bytes=limit)
        except CloudProviderError:
            raise
        except OneDrivePermissionDenied as exc:
            raise CloudProviderError(str(exc), 403, "ONEDRIVE_PERMISSION_DENIED") from exc
        except OneDriveAuthError as exc:
            raise CloudProviderError(str(exc), 401, "ONEDRIVE_AUTH_REVOKED") from exc
        except OneDriveNotFound as exc:
            raise CloudProviderError(str(exc), 404, "ONEDRIVE_NOT_FOUND") from exc
        except OneDriveError as exc:
            raise CloudProviderError(str(exc), 502, "ONEDRIVE_ERROR") from exc
        return data


def get_provider(name: str, db: Session, user: User) -> CloudDocumentProvider:
    if name == "drive":
        return GoogleDriveProvider(db, user)
    if name == "dropbox":
        return DropboxProvider(db, user)
    if name == "onedrive":
        return OneDriveProvider(db, user)
    raise CloudProviderError("Unsupported cloud provider.", 400, "UNSUPPORTED_PROVIDER")
