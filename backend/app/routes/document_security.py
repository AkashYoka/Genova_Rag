"""Document security status, rescan, review, and GuardDuty result intake."""
from __future__ import annotations

import hmac
import logging
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.auth import get_current_admin, get_current_user
from app.config import get_settings
from app.database import get_db
from app.exceptions import NotFoundException
from app.models import Document, DocumentSecurity, DocumentSecurityEvent, User
from app.security.document_security import (
    record_guardduty_result,
    security_label,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["Document security"])


class ReviewDecision(BaseModel):
    decision: str = Field(..., pattern="^(approve|reject)$")


class GuardDutyResult(BaseModel):
    document_id: str
    status: str
    detail: Optional[str] = ""


def _owned(db: Session, document_id: str, user: User) -> Document:
    doc = (
        db.query(Document)
        .filter(
            Document.id == document_id,
            Document.user_id == user.id,
            Document.is_deleted.is_(False),
        )
        .first()
    )
    if not doc:
        raise NotFoundException("Document")
    return doc


@router.get("/{document_id}/security")
def get_document_security(
    document_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    doc = _owned(db, document_id, user)
    row = db.query(DocumentSecurity).filter(DocumentSecurity.document_id == str(doc.id)).first()
    return {
        "document_id": str(doc.id),
        "security_state": doc.security_state,
        "security_label": doc.security_label or security_label(doc.security_state or ""),
        "security_reason": doc.security_reason,
        "decision": doc.security_decision,
        "malware_status": row.malware_status if row else None,
        "pdf_inspection_status": row.pdf_inspection_status if row else None,
        "cdr_status": row.cdr_status if row else None,
        "prompt_injection_risk": row.prompt_injection_risk if row else None,
    }


@router.post("/{document_id}/security/rescan")
def rescan_document(
    document_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    doc = _owned(db, document_id, user)
    row = db.query(DocumentSecurity).filter(DocumentSecurity.document_id == str(doc.id)).first()
    if row:
        row.state = "QUARANTINED"
        row.review_approved = False
        row.updated_at = row.updated_at
    doc.security_state = "QUARANTINED"
    doc.security_label = "Security scan in progress"
    doc.status = "pending"
    doc.processing_stage = "queued"
    db.commit()
    from app.routes.documents import _queue_ingest

    _queue_ingest(
        document_id=doc.id,
        filepath="",
        original_name=doc.original_name,
        user_id=str(user.id),
        background_tasks=None,
        db=db,
    )
    return {"document_id": str(doc.id), "security_label": doc.security_label}


@router.post("/{document_id}/security/review")
def review_document(
    document_id: str,
    payload: ReviewDecision,
    admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    doc = db.query(Document).filter(Document.id == document_id, Document.is_deleted.is_(False)).first()
    if not doc:
        raise NotFoundException("Document")
    row = db.query(DocumentSecurity).filter(DocumentSecurity.document_id == str(doc.id)).first()
    if not row or row.state != "SECURITY_REVIEW_REQUIRED":
        raise HTTPException(status_code=409, detail="Document is not waiting for security review")
    if payload.decision == "approve":
        row.review_approved = True
        row.state = "APPROVED"
        doc.security_state = "APPROVED"
        doc.security_label = "Document approved"
        doc.status = "pending"
        doc.error_message = None
        db.commit()
        from app.routes.documents import _queue_ingest

        _queue_ingest(
            document_id=doc.id,
            filepath="",
            original_name=doc.original_name,
            user_id=str(doc.user_id),
            background_tasks=None,
            db=db,
        )
    else:
        row.state = "REJECTED"
        row.decision = "MALICIOUS"
        doc.security_state = "REJECTED"
        doc.security_label = "Document rejected"
        doc.security_reason = "This document was not approved after security review."
        doc.status = "failed"
        doc.error_message = doc.security_reason
        db.commit()
    return {"document_id": str(doc.id), "security_state": doc.security_state}


@router.get("/{document_id}/security/events")
def security_events(
    document_id: str,
    admin: User = Depends(get_current_admin),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(DocumentSecurityEvent)
        .filter(DocumentSecurityEvent.document_id == document_id)
        .order_by(DocumentSecurityEvent.created_at.asc())
        .all()
    )
    return {
        "events": [
            {
                "from_state": row.from_state,
                "to_state": row.to_state,
                "detail": row.detail,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in rows
        ]
    }


@router.post("/security/guardduty-result")
def guardduty_result(
    payload: GuardDutyResult,
    db: Session = Depends(get_db),
    x_guardduty_secret: Optional[str] = Header(default=None),
):
    settings = get_settings()
    expected = getattr(settings, "GUARDDUTY_WEBHOOK_SECRET", "") or ""
    if not expected or not x_guardduty_secret or not hmac.compare_digest(expected, x_guardduty_secret):
        raise HTTPException(status_code=403, detail="Forbidden")
    record_guardduty_result(db, payload.document_id, payload.status, payload.detail or "")
    if (payload.status or "").upper() == "NO_THREATS_FOUND":
        doc = db.query(Document).filter(Document.id == payload.document_id).first()
        if doc and (doc.security_state or "") in {"SCANNING", "QUARANTINED", None}:
            from app.routes.documents import _queue_ingest

            doc.status = "pending"
            db.commit()
            _queue_ingest(
                document_id=doc.id,
                filepath="",
                original_name=doc.original_name,
                user_id=str(doc.user_id),
                background_tasks=None,
                db=db,
            )
    return {"accepted": True}
