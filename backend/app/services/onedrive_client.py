"""Microsoft Graph client and OAuth helpers for OneDrive.

Delegated permissions (authorize):
  openid, profile, offline_access,
  https://graph.microsoft.com/User.Read,
  https://graph.microsoft.com/Files.Read

Supports personal Microsoft accounts and work/school accounts when the Entra
app ``signInAudience`` is ``AzureADandPersonalMicrosoftAccount`` and
``MICROSOFT_TENANT_ID=common``.

Tokens stay on the server. Never log access tokens, refresh tokens, auth codes,
or client secrets.
"""
from __future__ import annotations

import base64
import logging
import re
from typing import Any, Optional
from urllib.parse import urlencode, urlparse

import httpx

from app.config import get_settings
from app.services.cloud_http import cloud_http_client

logger = logging.getLogger(__name__)

GRAPH_BASE = "https://graph.microsoft.com/v1.0"
ANON_SHARE_BASE = "https://api.onedrive.com/v1.0"

# Full Graph resource scopes are more reliable across personal + org accounts
# on the v2 endpoint than short names alone.
ONEDRIVE_SCOPES = (
    "openid",
    "profile",
    "offline_access",
    "https://graph.microsoft.com/User.Read",
    "https://graph.microsoft.com/Files.Read",
)

ALLOWED_SHARE_HOSTS = {
    "1drv.ms",
    "onedrive.live.com",
    "www.onedrive.live.com",
    "onedrive.com",
    "www.onedrive.com",
}

_USER_AGENT = "GenovaAI-OneDrive/1.0"
_SECRET_LIKE = re.compile(
    r"(?i)(access_token|refresh_token|id_token|client_secret|code)=([^&\s]+)"
)


class OneDriveError(Exception):
    """Base class for OneDrive failures."""


class OneDriveNotConfigured(OneDriveError):
    """Microsoft app credentials are missing."""


class OneDriveAuthError(OneDriveError):
    """Token expired, revoked, or OAuth exchange failed."""


class OneDrivePermissionDenied(OneDriveError):
    """The folder or file is private or access was revoked."""


class OneDriveNotFound(OneDriveError):
    """The item or share no longer exists."""


class OneDriveNetworkError(OneDriveError):
    """Transient transport or server failure."""


class OneDriveInvalidLink(OneDriveError):
    """The pasted URL is not a supported OneDrive share."""


def _settings():
    return get_settings()


def is_configured() -> bool:
    s = _settings()
    return bool((s.MICROSOFT_CLIENT_ID or "").strip() and (s.MICROSOFT_CLIENT_SECRET or "").strip())


def _require_configured() -> None:
    if not is_configured():
        raise OneDriveNotConfigured(
            "OneDrive is not configured on the server "
            "(MICROSOFT_CLIENT_ID / MICROSOFT_CLIENT_SECRET are missing)."
        )


def redirect_uri() -> str:
    """Exact redirect URI sent to Microsoft (must match Entra Web redirect URIs)."""
    raw = (_settings().MICROSOFT_REDIRECT_URI or "").strip()
    return raw.rstrip("/") if raw.endswith("/") and raw.count("/") > 3 else raw


def _tenant() -> str:
    """Authority tenant segment: ``common`` (personal+org) or a directory GUID."""
    tenant = (_settings().MICROSOFT_TENANT_ID or "common").strip() or "common"
    if not all(ch.isalnum() or ch in "-." for ch in tenant):
        return "common"
    return tenant


def authority_supports_personal_accounts() -> bool:
    return _tenant().lower() in {"common", "consumers"}


def authorize_url() -> str:
    return f"https://login.microsoftonline.com/{_tenant()}/oauth2/v2.0/authorize"


def token_url() -> str:
    return f"https://login.microsoftonline.com/{_tenant()}/oauth2/v2.0/token"


def scope_string() -> str:
    return " ".join(ONEDRIVE_SCOPES)


def oauth_public_config() -> dict[str, Any]:
    """Non-secret OAuth settings for status/diagnostics UIs."""
    s = _settings()
    return {
        "configured": is_configured(),
        "tenant": _tenant(),
        "authority": f"https://login.microsoftonline.com/{_tenant()}",
        "redirect_uri": redirect_uri(),
        "scopes": list(ONEDRIVE_SCOPES),
        "supports_personal_accounts": authority_supports_personal_accounts(),
        "client_id_configured": bool((s.MICROSOFT_CLIENT_ID or "").strip()),
        "client_secret_configured": bool((s.MICROSOFT_CLIENT_SECRET or "").strip()),
    }


def _client(*, timeout: float = 60.0) -> httpx.Client:
    return cloud_http_client(timeout=timeout, headers={"User-Agent": _USER_AGENT})


def _redact(text: str) -> str:
    if not text:
        return ""
    return _SECRET_LIKE.sub(r"\1=[REDACTED]", text)


def _safe_oauth_error_payload(response: httpx.Response) -> dict[str, Any]:
    """Extract Microsoft OAuth error fields without secrets."""
    payload: dict[str, Any] = {"http_status": response.status_code}
    try:
        data = response.json()
    except Exception:
        payload["body_preview"] = _redact((response.text or "")[:200])
        return payload
    if not isinstance(data, dict):
        return payload
    for key in ("error", "error_codes", "error_uri", "correlation_id", "trace_id", "timestamp"):
        if key in data and data[key] is not None:
            payload[key] = data[key]
    desc = data.get("error_description")
    if isinstance(desc, str) and desc.strip():
        payload["error_description"] = _redact(desc.strip())[:400]
    return payload


def map_oauth_error(error: str | None, description: str | None = None) -> str:
    """Turn Microsoft OAuth error codes into actionable operator messages."""
    err = (error or "").strip().lower()
    desc = _redact((description or "").strip())
    desc_l = desc.lower()
    redirect = redirect_uri() or "(MICROSOFT_REDIRECT_URI unset)"
    tenant = _tenant()

    if err in {"access_denied", "consent_required"}:
        return desc or "OneDrive access was denied. Approve Files.Read when prompted and try again."

    if err == "unauthorized_client" or "not enabled for consumers" in desc_l:
        return (
            "This Entra app is not enabled for personal Microsoft accounts. "
            "In Azure Portal → App registration → Authentication, set supported "
            "account types to “Accounts in any organizational directory and personal "
            "Microsoft accounts” (Manifest signInAudience="
            "AzureADandPersonalMicrosoftAccount), ensure MICROSOFT_TENANT_ID=common, "
            "then reconnect OneDrive."
        )

    if err == "server_error":
        return (
            "Microsoft returned server_error during OneDrive sign-in. "
            "Usually the Entra app audience, redirect URI, or client secret is wrong. "
            f"Confirm Web redirect URI is exactly `{redirect}`, "
            f"authority tenant is `{tenant}` (use `common` for personal + work), "
            "signInAudience allows personal accounts if you use Outlook.com, "
            "and MICROSOFT_CLIENT_SECRET is a valid active secret. "
            "Then disconnect and connect again."
            + (f" Details: {desc}" if desc else "")
        )

    if err in {"invalid_client", "invalid_grant"} or "AADSTS7000215" in desc or "AADSTS700016" in desc:
        return (
            desc
            or "Microsoft rejected the OneDrive app credentials. Check Client ID, "
            "Client Secret, and tenant, then reconnect."
        )

    if err == "invalid_request" and "redirect" in desc_l:
        return (
            f"Redirect URI mismatch. Add exactly `{redirect}` as a Web redirect URI "
            "in the Entra app registration (localhost and 127.0.0.1 are different)."
        )

    if desc:
        return f"{error}: {desc}" if error else desc
    if error:
        return f"OneDrive sign-in failed ({error})."
    return "OneDrive sign-in failed."


def is_onedrive_host(host: str) -> bool:
    host = (host or "").lower().rstrip(".")
    if host in ALLOWED_SHARE_HOSTS:
        return True
    return host.endswith(".sharepoint.com") or host.endswith(".onedrive.com")


def normalize_share_link(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        raise OneDriveInvalidLink("OneDrive link is empty")
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        raise OneDriveInvalidLink("OneDrive link must start with http:// or https://")
    if parsed.username or parsed.password:
        raise OneDriveInvalidLink("OneDrive links must not include credentials")
    host = (parsed.hostname or "").lower()
    if not is_onedrive_host(host):
        raise OneDriveInvalidLink(
            "That is not a OneDrive link. Paste a onedrive.live.com, 1drv.ms, or SharePoint share link."
        )
    return raw


def encode_share_url(url: str) -> str:
    encoded = base64.urlsafe_b64encode(url.encode("utf-8")).decode("ascii").rstrip("=")
    return f"u!{encoded}"


def build_authorize_url(state: str) -> str:
    _require_configured()
    s = _settings()
    redir = redirect_uri()
    if not redir:
        raise OneDriveNotConfigured("MICROSOFT_REDIRECT_URI is not set.")
    params = {
        "client_id": s.MICROSOFT_CLIENT_ID.strip(),
        "response_type": "code",
        "redirect_uri": redir,
        "response_mode": "query",
        "scope": scope_string(),
        "state": state,
        "prompt": "select_account",
    }
    logger.info(
        "OneDrive OAuth authorize started tenant=%s redirect_host=%s personal=%s",
        _tenant(),
        urlparse(redir).hostname,
        authority_supports_personal_accounts(),
    )
    return f"{authorize_url()}?{urlencode(params)}"


def _token_request(data: dict[str, str], *, purpose: str) -> dict[str, Any]:
    _require_configured()
    s = _settings()
    payload = dict(data)
    payload.setdefault("client_id", s.MICROSOFT_CLIENT_ID.strip())
    payload.setdefault("client_secret", s.MICROSOFT_CLIENT_SECRET.strip())
    try:
        with _client() as client:
            response = client.post(token_url(), data=payload)
    except httpx.HTTPError as exc:
        logger.warning("OneDrive token network error purpose=%s err=%s", purpose, type(exc).__name__)
        raise OneDriveNetworkError(f"Network error talking to Microsoft: {exc}") from exc

    if response.status_code != 200:
        safe = _safe_oauth_error_payload(response)
        logger.warning("OneDrive token exchange failed purpose=%s details=%s", purpose, safe)
        err = str(safe.get("error") or "")
        desc = str(safe.get("error_description") or "")
        raise OneDriveAuthError(map_oauth_error(err or f"http_{response.status_code}", desc))

    try:
        body = response.json()
    except ValueError as exc:
        raise OneDriveNetworkError("Microsoft returned an invalid token response") from exc
    if not isinstance(body, dict) or not body.get("access_token"):
        logger.warning("OneDrive token response missing access_token purpose=%s", purpose)
        raise OneDriveAuthError(
            "Microsoft did not return an access token. Reconnect OneDrive and try again."
        )
    logger.info(
        "OneDrive token exchange ok purpose=%s expires_in=%s scope_present=%s",
        purpose,
        body.get("expires_in"),
        bool(body.get("scope")),
    )
    return body


def exchange_code(code: str) -> dict[str, Any]:
    """Exchange an authorization code. Do not re-send scope (avoids some server_errors)."""
    _require_configured()
    if not (code or "").strip():
        raise OneDriveAuthError("Missing OneDrive authorization code.")
    return _token_request(
        {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri(),
        },
        purpose="authorization_code",
    )


def refresh_access_token(refresh_token: str) -> dict[str, Any]:
    if not (refresh_token or "").strip():
        raise OneDriveAuthError("Missing OneDrive refresh token. Reconnect OneDrive.")
    return _token_request(
        {
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
        },
        purpose="refresh_token",
    )


def _graph_error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
        err = payload.get("error") or {}
        if isinstance(err, dict):
            return str(err.get("message") or err.get("code") or "").strip()
    except Exception:
        pass
    return ""


def _raise_graph(response: httpx.Response) -> None:
    detail = _graph_error_message(response)
    detail_l = detail.lower()
    logger.warning(
        "OneDrive Graph error status=%s detail=%s",
        response.status_code,
        (detail or "")[:240],
    )

    if response.status_code == 401:
        raise OneDriveAuthError(
            "OneDrive access expired or was revoked. Reconnect OneDrive in Settings."
        )
    if response.status_code == 403:
        raise OneDrivePermissionDenied(
            detail
            or "OneDrive denied access. The folder may be private, or access was revoked."
        )
    if response.status_code == 404:
        raise OneDriveNotFound(
            detail or "OneDrive item was not found or the share was revoked."
        )
    if response.status_code == 429:
        raise OneDriveNetworkError("OneDrive rate limit reached — try again shortly")
    if response.status_code >= 500:
        raise OneDriveNetworkError(
            f"OneDrive is unavailable (HTTP {response.status_code})"
        )
    if "spo license" in detail_l or ("sharepoint" in detail_l and "license" in detail_l):
        raise OneDriveError(
            "This Microsoft account’s directory has no OneDrive/SharePoint license. "
            "Personal Outlook.com accounts need MICROSOFT_TENANT_ID=common and an Entra "
            "app enabled for personal accounts, then reconnect. Work accounts need a "
            "OneDrive-licensed Microsoft 365 tenant."
        )
    if detail:
        raise OneDriveError(f"OneDrive request failed: {detail}")
    raise OneDriveError(f"OneDrive request failed (HTTP {response.status_code})")


def graph_get(
    path_or_url: str,
    access_token: Optional[str],
    *,
    params: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    if path_or_url.startswith("https://"):
        parsed = urlparse(path_or_url)
        host = (parsed.hostname or "").lower()
        if host not in {"graph.microsoft.com", "api.onedrive.com"}:
            raise OneDriveError("Refusing to follow an unexpected OneDrive pagination URL")
        url = path_or_url
    else:
        url = f"{GRAPH_BASE}{path_or_url}"

    headers = {"Accept": "application/json"}
    if access_token:
        headers["Authorization"] = f"Bearer {access_token}"
    try:
        with _client() as client:
            response = client.get(url, headers=headers, params=params)
    except httpx.HTTPError as exc:
        raise OneDriveNetworkError(f"Network error talking to OneDrive: {exc}") from exc
    if response.status_code != 200:
        _raise_graph(response)
    try:
        return response.json()
    except ValueError as exc:
        raise OneDriveNetworkError("OneDrive returned invalid JSON") from exc


def graph_list_children(
    access_token: Optional[str],
    *,
    item_id: Optional[str] = None,
    share_url: Optional[str] = None,
    anonymous: bool = False,
) -> list[dict[str, Any]]:
    if share_url and item_id:
        share_id = encode_share_url(share_url)
        if anonymous:
            path = f"{ANON_SHARE_BASE}/shares/{share_id}/driveItem/items/{item_id}/children"
            first = f"{ANON_SHARE_BASE}/shares/{share_id}/items/{item_id}/children"
            try:
                payload = graph_get(first, None)
            except OneDriveError:
                payload = graph_get(path, None)
        else:
            payload = graph_get(
                f"/shares/{share_id}/driveItem",
                access_token,
            )
            drive_id = ((payload.get("parentReference") or {}).get("driveId"))
            if item_id and item_id != payload.get("id"):
                if drive_id:
                    payload = graph_get(
                        f"/drives/{drive_id}/items/{item_id}/children",
                        access_token,
                    )
                else:
                    payload = graph_get(
                        f"/shares/{share_id}/items/{item_id}/children",
                        access_token,
                    )
            else:
                payload = graph_get(
                    f"/shares/{share_id}/driveItem/children",
                    access_token,
                )
    elif share_url:
        share_id = encode_share_url(share_url)
        if anonymous:
            payload = graph_get(
                f"{ANON_SHARE_BASE}/shares/{share_id}/driveItem/children",
                None,
            )
        else:
            payload = graph_get(
                f"/shares/{share_id}/driveItem/children",
                access_token,
            )
    elif item_id and item_id not in {"", "root"}:
        payload = graph_get(
            f"/me/drive/items/{item_id}/children",
            access_token,
            params={"$top": "200"},
        )
    else:
        payload = graph_get(
            "/me/drive/root/children",
            access_token,
            params={"$top": "200"},
        )

    items = list(payload.get("value") or [])
    next_link = payload.get("@odata.nextLink")
    pages = 0
    while next_link and pages < 10:
        pages += 1
        payload = graph_get(next_link, None if anonymous else access_token)
        items.extend(payload.get("value") or [])
        next_link = payload.get("@odata.nextLink")
    return items


def graph_item(
    access_token: Optional[str],
    item_id: str,
    *,
    share_url: Optional[str] = None,
    anonymous: bool = False,
) -> dict[str, Any]:
    if share_url:
        share_id = encode_share_url(share_url)
        if anonymous:
            root = graph_get(f"{ANON_SHARE_BASE}/shares/{share_id}/driveItem", None)
        else:
            root = graph_get(f"/shares/{share_id}/driveItem", access_token)
        if not item_id or item_id in {"root", root.get("id")}:
            return root
        drive_id = (root.get("parentReference") or {}).get("driveId")
        if anonymous:
            return graph_get(
                f"{ANON_SHARE_BASE}/shares/{share_id}/items/{item_id}",
                None,
            )
        if drive_id:
            return graph_get(f"/drives/{drive_id}/items/{item_id}", access_token)
        return root
    if not item_id or item_id == "root":
        return graph_get("/me/drive/root", access_token)
    return graph_get(f"/me/drive/items/{item_id}", access_token)


def is_allowed_onedrive_download_host(host: str) -> bool:
    """Allow Microsoft Graph pre-authenticated download CDN hosts only."""
    host = (host or "").lower().rstrip(".")
    if not host:
        return False
    suffixes = (
        ".sharepoint.com",
        ".sharepointonline.com",
        ".sharepoint-df.com",
        ".live.com",
        ".1drv.com",
        ".onedrive.com",
        ".microsoft.com",
        ".microsoftpersonalcontent.com",  # personal OneDrive CDN
        ".office.net",
        ".office.com",
        ".svc.ms",
        ".files.1drv.com",
        ".spoppe.com",
    )
    if any(host == s[1:] or host.endswith(s) for s in suffixes):
        return True
    # Exact service hosts (no subdomain).
    if host in {
        "sharepoint.com",
        "onedrive.com",
        "1drv.com",
        "live.com",
        "microsoftpersonalcontent.com",
    }:
        return True
    return "sharepoint" in host


def download_item(
    access_token: Optional[str],
    item_id: str,
    *,
    share_url: Optional[str] = None,
    anonymous: bool = False,
    max_bytes: int,
) -> bytes:
    meta = graph_item(
        access_token,
        item_id,
        share_url=share_url,
        anonymous=anonymous,
    )
    download_url = meta.get("@microsoft.graph.downloadUrl") or meta.get(
        "@content.downloadUrl"
    )
    headers: dict[str, str] = {}
    if download_url:
        parsed = urlparse(download_url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme == "https" and is_allowed_onedrive_download_host(host):
            url = download_url
        else:
            # Prefer Graph /content fallback over failing the preview — never
            # follow an untrusted host. Log hostname only (URL may contain tokens).
            logger.warning(
                "OneDrive download host not allowlisted; using Graph content API host=%s",
                host or "(none)",
            )
            download_url = None

    if not download_url:
        if share_url and anonymous:
            share_id = encode_share_url(share_url)
            url = f"{ANON_SHARE_BASE}/shares/{share_id}/items/{item_id}/content"
        elif share_url:
            share_id = encode_share_url(share_url)
            drive_id = (meta.get("parentReference") or {}).get("driveId")
            if drive_id:
                url = f"{GRAPH_BASE}/drives/{drive_id}/items/{item_id}/content"
            else:
                url = f"{GRAPH_BASE}/shares/{share_id}/items/{item_id}/content"
            headers["Authorization"] = f"Bearer {access_token}"
        else:
            url = f"{GRAPH_BASE}/me/drive/items/{item_id}/content"
            headers["Authorization"] = f"Bearer {access_token}"

    try:
        with _client(timeout=180.0) as client:
            with client.stream("GET", url, headers=headers) as response:
                if response.status_code in (401, 403, 404) or response.status_code >= 400:
                    _raise_graph(response)
                chunks: list[bytes] = []
                total = 0
                for chunk in response.iter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise OneDriveError(
                            "This PDF exceeds the maximum upload size"
                        )
                    chunks.append(chunk)
                return b"".join(chunks)
    except OneDriveError:
        raise
    except httpx.HTTPError as exc:
        raise OneDriveNetworkError(
            f"Network error downloading from OneDrive: {exc}"
        ) from exc


def get_profile(access_token: str) -> dict[str, Any]:
    return graph_get("/me", access_token)


def probe_drive_access(access_token: str) -> dict[str, Any]:
    """Lightweight post-connect check that OneDrive Graph access works."""
    try:
        root = graph_get("/me/drive/root", access_token)
        return {
            "ok": True,
            "drive_id": (root.get("parentReference") or {}).get("driveId"),
            "name": root.get("name") or "root",
        }
    except OneDriveError as exc:
        return {"ok": False, "error": str(exc)}
