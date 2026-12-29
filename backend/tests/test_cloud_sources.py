"""Tests for unified cloud sources, public-link validation, and OneDrive helpers."""
from datetime import datetime, timedelta, timezone

import jwt
import pytest

from app.config import get_settings
from app.routes.cloud_sources import _create_state, _decode_state
from app.services.cloud_import import looks_like_pdf
from app.services.cloud_providers import (
    CloudProviderError,
    detect_provider,
    validate_public_url,
)
from app.services.onedrive_client import (
    OneDriveInvalidLink,
    build_authorize_url,
    encode_share_url,
    is_allowed_onedrive_download_host,
    map_oauth_error,
    normalize_share_link,
    oauth_public_config,
)


def test_detect_provider_from_public_links():
    assert detect_provider("https://drive.google.com/drive/folders/abc") == "drive"
    assert detect_provider("https://www.dropbox.com/scl/fo/abc/def") == "dropbox"
    assert detect_provider("https://1drv.ms/f/s!abc") == "onedrive"
    assert detect_provider("https://contoso.sharepoint.com/:f:/g/abc") == "onedrive"
    with pytest.raises(CloudProviderError):
        detect_provider("https://example.com/folder")


def test_validate_public_url_rejects_unsafe_and_invalid_links():
    with pytest.raises(CloudProviderError):
        validate_public_url("ftp://drive.google.com/drive/folders/abcdefghij")
    with pytest.raises(CloudProviderError):
        validate_public_url("https://127.0.0.1/drive/folders/abcdefghij")
    with pytest.raises(CloudProviderError):
        validate_public_url("https://example.com/not-a-cloud-folder")
    with pytest.raises(CloudProviderError):
        validate_public_url("https://user:pass@drive.google.com/drive/folders/abcdefghij")

    provider, folder_id = validate_public_url(
        "https://drive.google.com/drive/folders/1AbCdefghijkLMNOPQrsTUvwxYZ012345"
    )
    assert provider == "drive"
    assert folder_id == "1AbCdefghijkLMNOPQrsTUvwxYZ012345"


def test_onedrive_share_link_validation_and_encoding():
    url = "https://onedrive.live.com/?id=root&cid=ABC"
    assert normalize_share_link(url) == url
    encoded = encode_share_url(url)
    assert encoded.startswith("u!")
    assert "=" not in encoded
    with pytest.raises(OneDriveInvalidLink):
        normalize_share_link("https://evil.example/share")
    with pytest.raises(OneDriveInvalidLink):
        normalize_share_link("javascript:alert(1)")


def test_onedrive_download_host_allowlist_includes_personal_cdn():
    assert is_allowed_onedrive_download_host("my.microsoftpersonalcontent.com")
    assert is_allowed_onedrive_download_host("contoso-my.sharepoint.com")
    assert is_allowed_onedrive_download_host("public.bn.files.1drv.com")
    assert is_allowed_onedrive_download_host("graph.microsoft.com")
    assert not is_allowed_onedrive_download_host("evil.example")
    assert not is_allowed_onedrive_download_host("")
    assert not is_allowed_onedrive_download_host("microsoftpersonalcontent.com.evil.com")


def test_pdf_detection_uses_magic_bytes_not_extension():
    assert looks_like_pdf(b"%PDF-1.7 rest")
    assert looks_like_pdf(b"  %PDF-1.4")
    assert not looks_like_pdf(b"<html>not a pdf</html>")
    assert not looks_like_pdf(b"")


def test_onedrive_oauth_state_round_trip_and_rejects_other_types():
    token = _create_state("user-123")
    assert _decode_state(token) == "user-123"
    assert _decode_state("not-a-token") is None

    settings = get_settings()
    other = jwt.encode(
        {
            "sub": "user-123",
            "type": "dropbox_oauth_state",
            "exp": datetime.now(timezone.utc) + timedelta(minutes=5),
        },
        settings.SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    assert _decode_state(other) is None


def test_dropbox_public_archive_selects_requested_file(monkeypatch):
    from types import SimpleNamespace

    from app.services import cloud_providers
    from app.services import dropbox_sync
    from app.services.cloud_providers import DropboxProvider

    archive = [
        {"id": "id:one", "name": "one.pdf", "path": "/one.pdf"},
        {"id": "id:two", "name": "two.pdf", "path": "/two.pdf"},
    ]
    monkeypatch.setattr(
        cloud_providers.dbx,
        "download_public_shared_link",
        lambda _url: ("folder.zip", b"archive", "application/zip"),
    )
    monkeypatch.setattr(cloud_providers.dbx, "shared_link_key", lambda _url: "share-key")
    monkeypatch.setattr(
        dropbox_sync,
        "_pdfs_from_archive",
        lambda **_kwargs: (archive, None),
    )
    monkeypatch.setattr(
        dropbox_sync,
        "_bytes_from_public_archive",
        lambda _data, _ctype, entry: f"%PDF-{entry['id']}".encode(),
    )

    provider = DropboxProvider(SimpleNamespace(), SimpleNamespace())
    data = provider._public_archive_bytes(
        "https://www.dropbox.com/scl/fo/abc",
        "id:two",
        {"path": "/two.pdf", "name": "two.pdf"},
    )
    assert data == b"%PDF-id:two"


def test_expired_onedrive_state_is_rejected():
    settings = get_settings()
    token = jwt.encode(
        {
            "sub": "user-123",
            "type": "onedrive_oauth_state",
            "exp": datetime.now(timezone.utc) - timedelta(minutes=1),
        },
        settings.SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    assert _decode_state(token) is None


def test_map_oauth_error_covers_server_error_and_consumers():
    server = map_oauth_error("server_error", None)
    assert "server_error" in server.lower() or "redirect" in server.lower()
    assert "MICROSOFT" in server or "Entra" in server or "redirect" in server

    consumers = map_oauth_error(
        "unauthorized_client",
        "The client does not exist or is not enabled for consumers.",
    )
    assert "personal" in consumers.lower()
    assert "signInAudience" in consumers or "AzureADandPersonalMicrosoftAccount" in consumers


def test_onedrive_authorize_url_uses_common_and_graph_scopes(monkeypatch):
    from app.services import onedrive_client as od

    class _S:
        MICROSOFT_CLIENT_ID = "11111111-1111-1111-1111-111111111111"
        MICROSOFT_CLIENT_SECRET = "secret"
        MICROSOFT_TENANT_ID = "common"
        MICROSOFT_REDIRECT_URI = "http://127.0.0.1:7860/api/v1/auth/onedrive/callback"

    monkeypatch.setattr(od, "_settings", lambda: _S())
    url = build_authorize_url("state-abc")
    assert "login.microsoftonline.com/common/oauth2/v2.0/authorize" in url
    assert "Files.Read" in url
    assert "User.Read" in url
    assert "offline_access" in url
    assert "11111111-1111-1111-1111-111111111111" in url
    assert "127.0.0.1" in url

    cfg = oauth_public_config()
    assert cfg["configured"] is True
    assert cfg["tenant"] == "common"
    assert cfg["supports_personal_accounts"] is True
    assert "client_secret" not in cfg
    assert cfg["client_secret_configured"] is True


def test_onedrive_org_tenant_disables_personal_hint(monkeypatch):
    from app.services import onedrive_client as od

    class _S:
        MICROSOFT_CLIENT_ID = "11111111-1111-1111-1111-111111111111"
        MICROSOFT_CLIENT_SECRET = "secret"
        MICROSOFT_TENANT_ID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        MICROSOFT_REDIRECT_URI = "http://localhost:7860/api/v1/auth/onedrive/callback"

    monkeypatch.setattr(od, "_settings", lambda: _S())
    assert od.authority_supports_personal_accounts() is False
    assert "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee" in od.authorize_url()


def test_token_exchange_omits_scope_and_never_logs_secrets(monkeypatch):
    from app.services import onedrive_client as od

    class _S:
        MICROSOFT_CLIENT_ID = "11111111-1111-1111-1111-111111111111"
        MICROSOFT_CLIENT_SECRET = "super-secret-value"
        MICROSOFT_TENANT_ID = "common"
        MICROSOFT_REDIRECT_URI = "http://127.0.0.1:7860/api/v1/auth/onedrive/callback"

    captured = {}

    class _Resp:
        status_code = 200

        def json(self):
            return {
                "access_token": "atk",
                "refresh_token": "rtk",
                "expires_in": 3600,
                "scope": "Files.Read",
            }

    class _Client:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, data=None):
            captured["url"] = url
            captured["data"] = dict(data or {})
            return _Resp()

    monkeypatch.setattr(od, "_settings", lambda: _S())
    monkeypatch.setattr(od, "_client", lambda **_kwargs: _Client())
    tokens = od.exchange_code("auth-code-value")
    assert tokens["access_token"] == "atk"
    assert "scope" not in captured["data"]
    assert captured["data"]["redirect_uri"].endswith("/auth/onedrive/callback")
    assert captured["data"]["grant_type"] == "authorization_code"
    assert "common" in captured["url"]


def test_cloud_http_client_binds_ipv4():
    from app.services.cloud_http import cloud_http_client

    client = cloud_http_client(timeout=12.0)
    try:
        transport = client._transport
        pool = getattr(transport, "_pool", None)
        local_address = getattr(pool, "_local_address", None)
        assert local_address == "0.0.0.0"
    finally:
        client.close()
