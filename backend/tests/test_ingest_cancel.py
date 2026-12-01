"""Phase 1: trash/cancel must stop in-flight ingestion cooperatively."""
from __future__ import annotations

import pytest

from app.models import Document
from app.services.ingest_control import (
    IngestCancelled,
    assert_ingest_allowed,
    clear_cancel_for_requeue,
    mark_ingest_aborted,
)
from app.services import document_ingestion


def test_assert_ingest_allowed_raises_when_trashed(client, db_session, user):
    doc = Document(
        user_id=user.id,
        filename="proc.txt",
        original_name="proc.txt",
        file_size=10,
        status="processing",
        processing_stage="layout_extract",
        processing_progress=20,
        is_deleted=True,
        cancel_requested=True,
    )
    db_session.add(doc)
    db_session.commit()

    with pytest.raises(IngestCancelled) as exc:
        assert_ingest_allowed(str(doc.id))
    assert exc.value.reason == "trashed"


def test_assert_ingest_allowed_raises_when_cancel_requested(client, db_session, user):
    doc = Document(
        user_id=user.id,
        filename="proc2.txt",
        original_name="proc2.txt",
        file_size=10,
        status="processing",
        cancel_requested=True,
    )
    db_session.add(doc)
    db_session.commit()

    with pytest.raises(IngestCancelled) as exc:
        assert_ingest_allowed(str(doc.id))
    assert exc.value.reason == "cancel_requested"


def test_soft_delete_processing_doc_sets_cancel_flags(
    client, auth_headers, db_session, user, monkeypatch
):
    doc = Document(
        user_id=user.id,
        filename="ingesting.txt",
        original_name="ingesting.txt",
        file_size=32,
        status="processing",
        processing_stage="semantic_chunk",
        processing_progress=45,
        celery_task_id="local_test_task",
    )
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)

    revoked = []

    def fake_revoke(task_id, document_id=None):
        revoked.append(task_id)

    monkeypatch.setattr(
        "app.services.ingest_control.revoke_celery_task", fake_revoke
    )

    response = client.delete(f"/api/v1/documents/{doc.id}", headers=auth_headers)
    assert response.status_code == 200

    db_session.refresh(doc)
    assert doc.is_deleted is True
    assert doc.cancel_requested is True
    assert doc.status == "cancelled"
    assert doc.processing_stage == "cancelled"
    # request_cancel always invokes revoke helper; helper itself no-ops local_*.
    assert revoked == ["local_test_task"]


def test_soft_delete_revokes_celery_task_id(
    client, auth_headers, db_session, user, monkeypatch
):
    doc = Document(
        user_id=user.id,
        filename="celery.txt",
        original_name="celery.txt",
        file_size=32,
        status="processing",
        celery_task_id="abc-celery-task-id",
    )
    db_session.add(doc)
    db_session.commit()

    revoked = {}

    def fake_revoke(task_id, document_id=None):
        revoked["task_id"] = task_id
        revoked["document_id"] = document_id

    monkeypatch.setattr(
        "app.services.ingest_control.revoke_celery_task", fake_revoke
    )

    response = client.delete(f"/api/v1/documents/{doc.id}", headers=auth_headers)
    assert response.status_code == 200
    assert revoked["task_id"] == "abc-celery-task-id"


def test_update_progress_raises_after_trash(client, db_session, user, monkeypatch):
    # Progress helpers close SessionLocal(); keep the shared test session open.
    monkeypatch.setattr(db_session, "close", lambda: None)

    doc = Document(
        user_id=user.id,
        filename="prog.txt",
        original_name="prog.txt",
        file_size=8,
        status="processing",
        processing_progress=10,
        processing_stage="materialize",
    )
    db_session.add(doc)
    db_session.commit()
    doc_id = str(doc.id)

    document_ingestion._update_progress(doc_id, 15, "materialize")
    assert db_session.get(Document, doc.id).processing_progress == 15

    row = db_session.get(Document, doc.id)
    row.is_deleted = True
    row.cancel_requested = True
    db_session.commit()

    with pytest.raises(IngestCancelled):
        document_ingestion._update_progress(doc_id, 40, "layout_extract")


def test_ingest_skips_when_cancel_already_set(client, db_session, user, monkeypatch):
    monkeypatch.setattr(db_session, "close", lambda: None)

    doc = Document(
        user_id=user.id,
        filename="skip.txt",
        original_name="skip.txt",
        file_size=8,
        status="cancelled",
        cancel_requested=True,
        processing_stage="cancelled",
    )
    db_session.add(doc)
    db_session.commit()
    doc_id = str(doc.id)

    called = {"store": False}

    def boom(**kwargs):
        called["store"] = True
        raise AssertionError("store_chunks must not run")

    monkeypatch.setattr("app.services.document_ingestion.store_chunks", boom)

    document_ingestion.ingest_document(
        document_id=doc_id,
        filepath="",
        original_name="skip.txt",
        user_id=str(user.id),
    )

    assert called["store"] is False
    assert db_session.get(Document, doc.id).status == "cancelled"


def test_soft_delete_ready_doc_keeps_ready_status(
    client, auth_headers, ready_document, db_session, monkeypatch
):
    monkeypatch.setattr(
        "app.services.ingest_control.revoke_celery_task", lambda *a, **k: None
    )
    response = client.delete(
        f"/api/v1/documents/{ready_document.id}", headers=auth_headers
    )
    assert response.status_code == 200
    db_session.refresh(ready_document)
    assert ready_document.is_deleted is True
    assert ready_document.cancel_requested is True
    # Finished docs stay ready so restore can re-enable retrieval without re-ingest.
    assert ready_document.status == "ready"


def test_clear_cancel_for_requeue_resets_flags(client, db_session, user):
    doc = Document(
        user_id=user.id,
        filename="retry.txt",
        original_name="retry.txt",
        file_size=4,
        status="cancelled",
        processing_stage="cancelled",
        cancel_requested=True,
    )
    db_session.add(doc)
    db_session.commit()

    clear_cancel_for_requeue(doc)
    db_session.commit()
    db_session.refresh(doc)
    assert doc.cancel_requested is False
    assert doc.status == "pending"
    assert doc.processing_stage == "queued"


def test_mark_ingest_aborted_does_not_promote_ready(
    client, db_session, user, monkeypatch
):
    monkeypatch.setattr(db_session, "close", lambda: None)

    doc = Document(
        user_id=user.id,
        filename="readyish.txt",
        original_name="readyish.txt",
        file_size=4,
        status="ready",
        processing_stage="completed",
        processing_progress=100,
    )
    db_session.add(doc)
    db_session.commit()
    doc_id = doc.id

    mark_ingest_aborted(str(doc_id), "trashed")
    assert db_session.get(Document, doc_id).status == "ready"


def test_restore_trashed_mid_ingest_requeues(
    client, auth_headers, db_session, user, monkeypatch
):
    monkeypatch.setattr(
        "app.services.ingest_control.revoke_celery_task", lambda *a, **k: None
    )
    queued = {}

    def fake_queue(**kwargs):
        queued.update(kwargs)
        return "local_restore"

    monkeypatch.setattr("app.routes.documents._queue_ingest", fake_queue)

    doc = Document(
        user_id=user.id,
        filename="restore-me.txt",
        original_name="restore-me.txt",
        file_size=16,
        status="cancelled",
        processing_stage="cancelled",
        cancel_requested=True,
        is_deleted=True,
    )
    db_session.add(doc)
    db_session.commit()

    response = client.post(
        f"/api/v1/documents/{doc.id}/restore", headers=auth_headers
    )
    assert response.status_code == 200
    body = response.json()
    assert body.get("task_id") == "local_restore"
    db_session.refresh(doc)
    assert doc.is_deleted is False
    assert doc.cancel_requested is False
    assert doc.status == "pending"
    assert queued.get("document_id") == doc.id


def test_restore_ready_doc_skips_requeue(
    client, auth_headers, ready_document, db_session, monkeypatch
):
    monkeypatch.setattr(
        "app.services.ingest_control.revoke_celery_task", lambda *a, **k: None
    )
    queued = {"n": 0}
    monkeypatch.setattr(
        "app.routes.documents._queue_ingest",
        lambda **kwargs: queued.__setitem__("n", queued["n"] + 1) or "x",
    )

    ready_document.is_deleted = True
    ready_document.cancel_requested = True
    db_session.commit()

    response = client.post(
        f"/api/v1/documents/{ready_document.id}/restore", headers=auth_headers
    )
    assert response.status_code == 200
    assert response.json().get("task_id") in (None, "")
    db_session.refresh(ready_document)
    assert ready_document.is_deleted is False
    assert ready_document.status == "ready"
    assert ready_document.cancel_requested is False
    assert queued["n"] == 0
