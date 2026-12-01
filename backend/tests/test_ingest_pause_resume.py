"""Phase 2: pause / resume / cancel + checkpoint helpers."""
from __future__ import annotations

import json

import pytest

from app.models import Document
from app.services.ingest_control import (
    IngestPaused,
    assert_ingest_allowed,
    clear_pause_for_resume,
    load_checkpoint,
    mark_stage_completed,
    request_pause,
    should_skip_stage,
)


def test_request_pause_sets_pausing(client, db_session, user):
    doc = Document(
        user_id=user.id,
        filename="p.txt",
        original_name="p.txt",
        file_size=8,
        status="processing",
        processing_stage="semantic_chunk",
        processing_progress=42,
    )
    db_session.add(doc)
    db_session.commit()

    request_pause(doc)
    db_session.commit()
    db_session.refresh(doc)
    assert doc.pause_requested is True
    assert doc.status == "pausing"


def test_assert_ingest_allowed_raises_pause(client, db_session, user, monkeypatch):
    monkeypatch.setattr(db_session, "close", lambda: None)
    doc = Document(
        user_id=user.id,
        filename="p2.txt",
        original_name="p2.txt",
        file_size=8,
        status="pausing",
        pause_requested=True,
    )
    db_session.add(doc)
    db_session.commit()

    with pytest.raises(IngestPaused):
        assert_ingest_allowed(str(doc.id))


def test_pause_and_resume_api(client, auth_headers, db_session, user, monkeypatch):
    doc = Document(
        user_id=user.id,
        filename="api-pause.txt",
        original_name="api-pause.txt",
        file_size=16,
        status="processing",
        processing_stage="embed_index",
        processing_progress=70,
        celery_task_id="local_x",
    )
    db_session.add(doc)
    db_session.commit()

    monkeypatch.setattr(
        "app.services.ingest_control.revoke_celery_task", lambda *a, **k: None
    )
    queued = {}

    def fake_queue(**kwargs):
        queued.update(kwargs)
        return "local_resume"

    monkeypatch.setattr(
        "app.routes.documents._queue_ingest", fake_queue
    )

    pause = client.post(
        f"/api/v1/documents/{doc.id}/pause", headers=auth_headers
    )
    assert pause.status_code == 200
    db_session.refresh(doc)
    assert doc.status == "pausing"
    assert doc.pause_requested is True

    # Simulate worker finishing the pause.
    doc.status = "paused"
    doc.pause_requested = False
    doc.processing_stage = "paused"
    doc.ingest_checkpoint = json.dumps(
        {
            "version": 1,
            "completed_stages": ["materialize", "semantic_chunk"],
            "embed_batches_done": 2,
            "embed_batch_size": 50,
            "chunk_count": 100,
            "page_count": 5,
        }
    )
    db_session.commit()

    resume = client.post(
        f"/api/v1/documents/{doc.id}/resume", headers=auth_headers
    )
    assert resume.status_code == 200
    assert resume.json().get("task_id") == "local_resume"
    db_session.refresh(doc)
    assert doc.status == "pending"
    assert doc.pause_requested is False
    assert queued.get("document_id") == doc.id


def test_cancel_api(client, auth_headers, db_session, user, monkeypatch):
    doc = Document(
        user_id=user.id,
        filename="c.txt",
        original_name="c.txt",
        file_size=8,
        status="processing",
        celery_task_id="celery-1",
    )
    db_session.add(doc)
    db_session.commit()

    revoked = {}
    monkeypatch.setattr(
        "app.services.ingest_control.revoke_celery_task",
        lambda task_id, document_id=None: revoked.update(
            {"task_id": task_id, "document_id": document_id}
        ),
    )

    response = client.post(
        f"/api/v1/documents/{doc.id}/cancel", headers=auth_headers
    )
    assert response.status_code == 200
    db_session.refresh(doc)
    assert doc.status == "cancelled"
    assert doc.cancel_requested is True
    assert revoked["task_id"] == "celery-1"


def test_checkpoint_skip_durable_only():
    cp = mark_stage_completed(
        {
            "version": 1,
            "completed_stages": [],
            "embed_batches_done": 0,
            "embed_batch_size": 50,
            "chunk_count": 0,
            "page_count": 0,
        },
        "semantic_chunk",
        chunk_count=12,
    )
    assert should_skip_stage(cp, "semantic_chunk") is False
    cp = mark_stage_completed(cp, "embed_index", chunk_count=12)
    assert should_skip_stage(cp, "embed_index") is True
    assert should_skip_stage(cp, "hierarchy") is False


def test_clear_pause_keeps_checkpoint(db_session, user):
    doc = Document(
        user_id=user.id,
        filename="keep.txt",
        original_name="keep.txt",
        file_size=4,
        status="paused",
        processing_stage="paused",
        ingest_checkpoint=json.dumps(
            {
                "version": 1,
                "completed_stages": ["embed_index"],
                "embed_batches_done": 0,
                "chunk_count": 9,
                "page_count": 2,
            }
        ),
    )
    db_session.add(doc)
    db_session.commit()

    clear_pause_for_resume(doc)
    db_session.commit()
    db_session.refresh(doc)
    assert doc.status == "pending"
    cp = load_checkpoint(doc)
    assert "embed_index" in cp["completed_stages"]
    assert cp["chunk_count"] == 9
