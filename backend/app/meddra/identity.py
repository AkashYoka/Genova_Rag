"""Map Genova RAG users onto the MedDRA coding identity dict."""

from __future__ import annotations

from typing import Any

from app.auth import _is_admin_user
from app.models import User


def as_meddra_user(user: User) -> dict[str, Any]:
    admin = _is_admin_user(user)
    return {
        "id": str(user.id),
        "username": user.username,
        "role": "admin" if admin else "coder",
    }
