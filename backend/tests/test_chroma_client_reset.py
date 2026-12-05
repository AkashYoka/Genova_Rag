"""Regression: stale Chroma handles after concurrent ingest must reopen."""
from __future__ import annotations

import sys
from unittest.mock import MagicMock


def _import_real_vectorstore():
    fake = sys.modules.get("app.rag.vectordb.vectorstore")
    if fake is not None:
        del sys.modules["app.rag.vectordb.vectorstore"]
    import app.rag.vectordb.vectorstore as vs

    return vs, fake


def test_chroma_retry_resets_client_on_error_finding_id(monkeypatch):
    vs, fake = _import_real_vectorstore()
    try:
        resets = []

        def _fake_reset(*, reason: str = "") -> None:
            resets.append(reason)

        monkeypatch.setattr(vs, "reset_chroma_client", _fake_reset)
        monkeypatch.setattr(vs, "_CHROMA_MAX_ATTEMPTS", 3)
        monkeypatch.setattr(vs, "_CHROMA_RETRY_BASE_SEC", 0.0)
        monkeypatch.setattr(vs, "_CHROMA_FINDING_ID_RETRY_BASE_SEC", 0.0)

        calls = {"n": 0}

        def _fn():
            calls["n"] += 1
            if calls["n"] < 3:
                raise Exception(
                    "Error executing plan: Internal error: Error finding id"
                )
            return "ok"

        class _NullCtx:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(vs, "_chroma_exclusive", lambda: _NullCtx())

        assert vs._chroma_retry("collection.query", _fn) == "ok"
        assert len(resets) == 2
        assert calls["n"] == 3
    finally:
        if fake is not None:
            sys.modules["app.rag.vectordb.vectorstore"] = fake


def test_chroma_retry_resets_client_on_failed_segments(monkeypatch):
    vs, fake = _import_real_vectorstore()
    try:
        resets = []

        def _fake_reset(*, reason: str = "") -> None:
            resets.append(reason)

        monkeypatch.setattr(vs, "reset_chroma_client", _fake_reset)
        monkeypatch.setattr(vs, "_CHROMA_MAX_ATTEMPTS", 3)
        monkeypatch.setattr(vs, "_CHROMA_RETRY_BASE_SEC", 0.0)
        monkeypatch.setattr(vs, "_CHROMA_FINDING_ID_RETRY_BASE_SEC", 0.0)

        calls = {"n": 0}

        def _fn():
            calls["n"] += 1
            if calls["n"] < 2:
                raise Exception(
                    "Error in compaction: Error getting collection with segments: "
                    "Failed to get segments"
                )
            return "ok"

        class _NullCtx:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(vs, "_chroma_exclusive", lambda: _NullCtx())

        assert vs._chroma_retry("get_or_create_collection", _fn) == "ok"
        assert len(resets) == 1
        assert calls["n"] == 2
        assert vs._is_chroma_segment_error(
            Exception("Error getting collection with segments: Failed to get segments")
        )
    finally:
        if fake is not None:
            sys.modules["app.rag.vectordb.vectorstore"] = fake


def test_chroma_exclusive_is_reentrant(monkeypatch, tmp_path):
    vs, fake = _import_real_vectorstore()
    try:
        monkeypatch.setattr(vs.settings, "CHROMA_PERSIST_DIR", str(tmp_path))
        vs._chroma_exclusive_depth = 0
        seen = []
        with vs._chroma_exclusive():
            seen.append(vs._chroma_exclusive_depth)
            with vs._chroma_exclusive():
                seen.append(vs._chroma_exclusive_depth)
            seen.append(vs._chroma_exclusive_depth)
        assert seen == [1, 2, 1]
        assert vs._chroma_exclusive_depth == 0
    finally:
        if fake is not None:
            sys.modules["app.rag.vectordb.vectorstore"] = fake


def test_reset_chroma_client_clears_handle(monkeypatch):
    vs, fake = _import_real_vectorstore()
    try:
        vs._chroma_client = MagicMock(name="stale")
        vs._client_opened_generation = 3
        vs.reset_chroma_client(reason="unit-test")
        assert vs._chroma_client is None
        assert vs._client_opened_generation == -1
    finally:
        if fake is not None:
            sys.modules["app.rag.vectordb.vectorstore"] = fake


def test_get_chroma_client_reopens_when_generation_changes(monkeypatch, tmp_path):
    vs, fake = _import_real_vectorstore()
    try:
        monkeypatch.setattr(vs.settings, "CHROMA_PERSIST_DIR", str(tmp_path))
        created = []

        class _FakeClient:
            def __init__(self, *args, **kwargs):
                created.append(kwargs.get("path") or args[:1])

        fake_chromadb = MagicMock()
        fake_chromadb.PersistentClient = _FakeClient
        fake_settings = MagicMock()
        monkeypatch.setitem(sys.modules, "chromadb", fake_chromadb)
        monkeypatch.setitem(
            sys.modules, "chromadb.config", MagicMock(Settings=fake_settings)
        )

        vs._chroma_client = None
        vs._client_opened_generation = -1

        first = vs.get_chroma_client()
        assert first is not None
        assert len(created) == 1
        opened_gen = vs._client_opened_generation

        vs.bump_chroma_generation(reason="unit-test")
        second = vs.get_chroma_client()
        assert second is not None
        assert len(created) == 2
        assert vs._client_opened_generation == opened_gen + 1
    finally:
        if fake is not None:
            sys.modules["app.rag.vectordb.vectorstore"] = fake


def test_query_chunks_soft_fails_on_finding_id(monkeypatch):
    vs, fake = _import_real_vectorstore()
    try:
        monkeypatch.setattr(vs, "_CHROMA_MAX_ATTEMPTS", 2)
        monkeypatch.setattr(vs, "_CHROMA_RETRY_BASE_SEC", 0.0)
        monkeypatch.setattr(vs, "_CHROMA_FINDING_ID_RETRY_BASE_SEC", 0.0)

        class _NullCtx:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(vs, "_chroma_exclusive", lambda: _NullCtx())
        monkeypatch.setattr(vs, "get_collection_name", lambda user_id: "user_test")

        def _boom():
            raise Exception(
                "Error executing plan: Internal error: Error finding id"
            )

        # Force _query path to raise via a stubbed get_chroma_client/collection.
        client = MagicMock()
        collection = MagicMock()
        collection.query.side_effect = Exception(
            "Error executing plan: Internal error: Error finding id"
        )
        client.get_collection.return_value = collection
        monkeypatch.setattr(vs, "get_chroma_client", lambda: client)
        resets = []
        monkeypatch.setattr(
            vs,
            "reset_chroma_client",
            lambda *, reason="": resets.append(reason),
        )

        assert vs.query_chunks([0.1, 0.2], user_id="u1", top_k=3) == []
        assert any("soft-fail" in r or "attempt" in r for r in resets)
    finally:
        if fake is not None:
            sys.modules["app.rag.vectordb.vectorstore"] = fake
