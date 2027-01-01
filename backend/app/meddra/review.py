"""Human review. Model output is never treated as an approved code."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from app.meddra import db
from app.meddra.coding import get_session, validate_code
from app.meddra.hierarchy import lookup_term


ALLOWED = {"approve", "reject", "select_alternative", "correct"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _session_review_status(session_id: str, fallback: str) -> str:
    candidates = db.query(
        "SELECT id, concept_text FROM coding_candidates WHERE session_id = ?",
        (session_id,),
    )
    if not candidates:
        return fallback
    concepts = {row["id"]: row["concept_text"] for row in candidates}
    latest = {}
    for decision in db.query(
        "SELECT candidate_id, action FROM coding_decisions WHERE session_id = ? ORDER BY rowid",
        (session_id,),
    ):
        concept = concepts.get(decision["candidate_id"])
        if concept is not None:
            latest[concept] = decision["action"]
    if set(concepts.values()) - set(latest):
        return "partially_reviewed"
    if all(action == "reject" for action in latest.values()):
        return "rejected"
    if any(action == "correct" for action in latest.values()):
        return "corrected"
    return "approved"


def apply_review(
    session_id: str,
    action: str,
    reviewer: str,
    candidate_id: str | None = None,
    selected_code: str | None = None,
    correction_code: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    if action not in ALLOWED:
        raise ValueError(f"Unsupported review action: {action}")
    session = db.query_one("SELECT * FROM coding_sessions WHERE id = ?", (session_id,))
    if not session:
        raise LookupError("Coding session not found")
    release_id = int(session["release_id"])
    candidate = None
    if candidate_id:
        candidate = db.query_one(
            "SELECT * FROM coding_candidates WHERE id = ? AND session_id = ?",
            (candidate_id, session_id),
        )
        if not candidate:
            raise LookupError("Candidate not found")

    final_code = None
    final_name = None
    status = "in_review"

    if action == "approve":
        if not candidate:
            raise ValueError("Approving requires a candidate_id")
        check = validate_code(candidate["term_code"], release_id)
        if not check["valid"]:
            raise ValueError(check["reason"])
        final_code = candidate["term_code"]
        final_name = candidate["term_name"]
        status = "approved"
        db.execute(
            "UPDATE coding_candidates SET review_status = 'approved' WHERE id = ?",
            (candidate_id,),
        )
    elif action == "reject":
        if not candidate:
            raise ValueError("Rejecting requires a candidate_id")
        status = "rejected"
        db.execute(
            "UPDATE coding_candidates SET review_status = 'rejected' WHERE id = ?",
            (candidate_id,),
        )
    elif action == "select_alternative":
        code = selected_code or (candidate["term_code"] if candidate else None)
        if not code:
            raise ValueError("select_alternative requires selected_code or candidate_id")
        check = validate_code(code, release_id)
        if not check["valid"]:
            raise ValueError(check["reason"])
        term = lookup_term(code, release_id)
        final_code = code
        final_name = term["term_name"] if term else None
        status = "approved"
        if candidate_id:
            db.execute(
                "UPDATE coding_candidates SET review_status = 'approved' WHERE id = ?",
                (candidate_id,),
            )
    elif action == "correct":
        if not correction_code:
            raise ValueError("Correction requires correction_code")
        check = validate_code(correction_code, release_id)
        if not check["valid"]:
            raise ValueError(check["reason"])
        term = lookup_term(correction_code, release_id)
        final_code = correction_code
        final_name = term["term_name"] if term else None
        status = "corrected"
        if candidate_id:
            db.execute(
                "UPDATE coding_candidates SET review_status = 'corrected' WHERE id = ?",
                (candidate_id,),
            )

    decision_id = uuid.uuid4().hex
    db.execute(
        """
        INSERT INTO coding_decisions(
            id, session_id, candidate_id, action, selected_code, selected_name,
            correction_code, notes, reviewer, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            decision_id,
            session_id,
            candidate_id,
            action,
            final_code,
            final_name,
            correction_code,
            notes,
            reviewer,
            _now(),
        ),
    )
    session_status = _session_review_status(session_id, status)
    db.execute(
        "UPDATE coding_sessions SET status = ?, updated_at = ? WHERE id = ?",
        (session_status, _now(), session_id),
    )
    snapshot = get_session(session_id)
    db.execute(
        "INSERT INTO review_history(session_id, decision_id, snapshot_json, created_at) VALUES (?, ?, ?, ?)",
        (session_id, decision_id, json.dumps(snapshot, default=str), _now()),
    )
    db.execute(
        "INSERT INTO audit_log(request_id, actor, action, detail, created_at) VALUES (?, ?, ?, ?, ?)",
        (None, reviewer, f"review.{action}", session_id, _now()),
    )
    return {
        "decision_id": decision_id,
        "session_id": session_id,
        "action": action,
        "status": status,
        "final_code": final_code,
        "final_term": final_name,
        "notes": notes,
    }


def coding_history(user_id: int | None, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    if user_id:
        rows = db.query(
            """
            SELECT * FROM coding_sessions
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (user_id, limit, offset),
        )
        total = db.query_one("SELECT COUNT(*) AS n FROM coding_sessions WHERE user_id = ?", (user_id,))
    else:
        rows = db.query(
            "SELECT * FROM coding_sessions ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
        total = db.query_one("SELECT COUNT(*) AS n FROM coding_sessions")
    items = []
    for row in rows:
        decisions = db.query(
            "SELECT action, selected_code, selected_name, created_at FROM coding_decisions WHERE session_id = ? ORDER BY created_at",
            (row["id"],),
        )
        items.append({**dict(row), "decisions": [dict(item) for item in decisions]})
    return {"total": int(total["n"]) if total else 0, "items": items}
