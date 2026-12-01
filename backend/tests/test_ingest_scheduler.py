"""Phase 3: bounded per-user ingest concurrency."""
from __future__ import annotations

from app.models import Document
from app.services import ingest_scheduler as sched


def test_enqueue_waits_when_at_capacity(db_session, user, monkeypatch):
    monkeypatch.setattr(sched, "max_active_per_user", lambda: 1)

    active = Document(
        user_id=user.id,
        filename="a.txt",
        original_name="a.txt",
        file_size=4,
        status="processing",
        processing_stage="embed_index",
    )
    waiting = Document(
        user_id=user.id,
        filename="b.txt",
        original_name="b.txt",
        file_size=4,
        status="pending",
        processing_stage="queued",
    )
    db_session.add_all([active, waiting])
    db_session.commit()

    started = {"n": 0}

    def fake_dispatch(**kwargs):
        started["n"] += 1
        return "local_started"

    monkeypatch.setattr(sched, "dispatch_ingest", fake_dispatch)

    task_id = sched.enqueue_or_wait(
        db=db_session,
        doc=waiting,
        filepath="",
        original_name=waiting.original_name,
        user_id=str(user.id),
    )
    assert task_id.startswith("queued_wait_")
    assert started["n"] == 0
    db_session.refresh(waiting)
    assert waiting.status == "pending"
    assert waiting.processing_stage == "queued"


def test_enqueue_starts_when_under_capacity(db_session, user, monkeypatch):
    monkeypatch.setattr(sched, "max_active_per_user", lambda: 2)

    doc = Document(
        user_id=user.id,
        filename="c.txt",
        original_name="c.txt",
        file_size=4,
        status="pending",
    )
    db_session.add(doc)
    db_session.commit()

    monkeypatch.setattr(
        sched, "dispatch_ingest", lambda **kwargs: "local_go"
    )

    task_id = sched.enqueue_or_wait(
        db=db_session,
        doc=doc,
        filepath="",
        original_name=doc.original_name,
        user_id=str(user.id),
    )
    assert task_id == "local_go"


def test_schedule_next_promotes_oldest(db_session, user, monkeypatch):
    monkeypatch.setattr(sched, "max_active_per_user", lambda: 1)
    monkeypatch.setattr(db_session, "close", lambda: None)
    monkeypatch.setattr("app.database.SessionLocal", lambda: db_session)

    older = Document(
        user_id=user.id,
        filename="old.txt",
        original_name="old.txt",
        file_size=4,
        status="pending",
        processing_stage="queued",
    )
    newer = Document(
        user_id=user.id,
        filename="new.txt",
        original_name="new.txt",
        file_size=4,
        status="pending",
        processing_stage="queued",
    )
    db_session.add_all([older, newer])
    db_session.commit()

    promoted = {}

    def fake_dispatch(**kwargs):
        promoted["document_id"] = kwargs["document_id"]
        return "local_promoted"

    monkeypatch.setattr(sched, "dispatch_ingest", fake_dispatch)

    task_id = sched.schedule_next_for_user(str(user.id))
    assert task_id == "local_promoted"
    assert str(promoted["document_id"]) == str(older.id)
