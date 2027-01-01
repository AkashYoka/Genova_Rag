"""Document access grants for knowledge documents."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException

from app.meddra import db

OPERATIONS = ("view", "upload", "delete", "manage_versions")
SCOPE_TYPES = ("global", "doc_type", "scope", "document")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def seed_default_grants() -> None:
    row = db.query_one("SELECT id FROM document_access_grants LIMIT 1")
    if row:
        return
    db.execute(
        """
        INSERT INTO document_access_grants(id, scope_type, scope_value, roles_json, operations_json, created_at, created_by)
        VALUES (?, 'global', '', ?, ?, ?, 'system')
        """,
        (
            str(uuid.uuid4()),
            json.dumps(["admin", "coder", "authenticated"]),
            json.dumps(list(OPERATIONS)),
            _now(),
        ),
    )


def list_grants() -> list[dict[str, Any]]:
    seed_default_grants()
    items = []
    for row in db.query("SELECT * FROM document_access_grants ORDER BY created_at DESC"):
        items.append(_grant_dict(row))
    return items


def _grant_dict(row: Any) -> dict[str, Any]:
    try:
        roles = json.loads(row["roles_json"] or "[]")
    except (TypeError, ValueError):
        roles = []
    try:
        operations = json.loads(row["operations_json"] or "[]")
    except (TypeError, ValueError, KeyError):
        operations = list(OPERATIONS)
    return {
        "id": row["id"],
        "scope_type": row["scope_type"],
        "scope_value": row["scope_value"],
        "roles": roles,
        "operations": operations,
        "created_at": row["created_at"],
        "created_by": row["created_by"],
    }


def add_grant(scope_type: str, scope_value: str, roles: list[str], operations: list[str], actor: str) -> dict[str, Any]:
    if scope_type not in SCOPE_TYPES:
        raise ValueError("Unknown scope type")
    cleaned_ops = [item for item in operations if item in OPERATIONS]
    if not roles or not cleaned_ops:
        raise ValueError("Select at least one role and one operation")
    grant_id = str(uuid.uuid4())
    db.execute(
        """
        INSERT INTO document_access_grants(id, scope_type, scope_value, roles_json, operations_json, created_at, created_by)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (grant_id, scope_type, scope_value or "", json.dumps(roles), json.dumps(cleaned_ops), _now(), actor),
    )
    row = db.query_one("SELECT * FROM document_access_grants WHERE id = ?", (grant_id,))
    return _grant_dict(row)


def delete_grant(grant_id: str) -> None:
    db.execute("DELETE FROM document_access_grants WHERE id = ?", (grant_id,))


def _matches(grant: dict[str, Any], document: dict[str, Any] | None) -> bool:
    scope_type = grant["scope_type"]
    if scope_type == "global":
        return True
    if document is None:
        return False
    value = (grant.get("scope_value") or "").strip().lower()
    if scope_type == "doc_type":
        return (document.get("doc_type") or "").lower() == value
    if scope_type == "scope":
        return (document.get("scope") or "").lower() == value
    if scope_type == "document":
        return (document.get("document_key") or "").lower() == value or (document.get("id") or "").lower() == value
    return False


def user_roles(user: dict[str, Any]) -> set[str]:
    role = (user.get("role") or "coder").lower()
    if role in {"user", "authenticated"}:
        role = "coder"
    roles = {role, "authenticated"}
    if role == "admin":
        roles.update({"administrator", "admin"})
    if role == "coder":
        roles.add("authenticated")
    return roles


def can(user: dict[str, Any], operation: str, document: dict[str, Any] | None = None) -> bool:
    if (user.get("role") or "") == "admin":
        return True
    seed_default_grants()
    roles = user_roles(user)
    for grant in list_grants():
        grant_roles = {str(item).lower() for item in grant.get("roles") or []}
        if not (roles & grant_roles) and "authenticated" not in grant_roles:
            continue
        if operation not in (grant.get("operations") or []):
            continue
        if _matches(grant, document):
            return True
    return False


def require(user: dict[str, Any], operation: str, document: dict[str, Any] | None = None) -> None:
    if not can(user, operation, document):
        raise HTTPException(status_code=403, detail="You do not have access to this document operation")
