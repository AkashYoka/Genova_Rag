"""Shared OAuth popup completion helper.

Microsoft/Google often clear ``window.opener`` (COOP). Redirecting the
callback to the frontend origin lets the popup notify Settings reliably.
"""

from __future__ import annotations

from urllib.parse import urlencode

from fastapi.responses import RedirectResponse

from app.config import get_settings


def oauth_popup_done_redirect(
    *,
    provider: str,
    success: bool,
    message: str,
) -> RedirectResponse:
    settings = get_settings()
    front = (settings.FRONTEND_URL or settings.APP_URL or "http://localhost:3000").rstrip(
        "/"
    )
    query = urlencode(
        {
            "provider": provider,
            "success": "1" if success else "0",
            "message": (message or "")[:500],
        }
    )
    return RedirectResponse(
        url=f"{front}/oauth/popup-done?{query}",
        status_code=302,
    )
