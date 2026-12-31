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
        stale = MagicMock(name="stale")
        vs._chroma_client = stale
        vs._client_opened_generation = 3
        vs.reset_chroma_client(reason="unit-test")
        assert vs._chroma_client is None
        assert vs._client_opened_generation == -1
        stale.close.assert_called_once()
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


def test_disk_io_522_is_retryable_but_not_segment_corruption():
    vs, fake = _import_real_vectorstore()
    try:
        err = Exception(
            "Database error: error returned from database: (code: 522) disk I/O error"
        )
        assert vs._is_chroma_io_error(err)
        assert vs._is_chroma_transient_error(err)
        assert vs._is_chroma_stale_handle_error(err)
        assert not vs._is_chroma_segment_error(err)
    finally:
        if fake is not None:
            sys.modules["app.rag.vectordb.vectorstore"] = fake


def test_chroma_retry_recovers_from_sqlite_522(monkeypatch):
    vs, fake = _import_real_vectorstore()
    try:
        resets = []
        monkeypatch.setattr(
            vs, "reset_chroma_client", lambda *, reason="": resets.append(reason)
        )
        monkeypatch.setattr(vs, "_CHROMA_MAX_ATTEMPTS", 3)
        monkeypatch.setattr(vs, "_CHROMA_RETRY_BASE_SEC", 0.0)
        monkeypatch.setattr(vs, "_CHROMA_FINDING_ID_RETRY_BASE_SEC", 0.0)
        monkeypatch.setattr(vs, "_CHROMA_IO_RETRY_BASE_SEC", 0.0)

        calls = {"n": 0}

        def _fn():
            calls["n"] += 1
            if calls["n"] < 3:
                raise Exception(
                    "Database error: error returned from database: "
                    "(code: 522) disk I/O error"
                )
            return "ok"

        class _NullCtx:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(vs, "_chroma_exclusive", lambda timeout_sec=None: _NullCtx())

        assert vs._chroma_retry("collection.add", _fn) == "ok"
        assert calls["n"] == 3
        assert len(resets) == 2
    finally:
        if fake is not None:
            sys.modules["app.rag.vectordb.vectorstore"] = fake


def test_chroma_retry_raises_transient_after_exhausted_522(monkeypatch):
    vs, fake = _import_real_vectorstore()
    try:
        monkeypatch.setattr(vs, "reset_chroma_client", lambda *, reason="": None)
        monkeypatch.setattr(vs, "_CHROMA_MAX_ATTEMPTS", 2)
        monkeypatch.setattr(vs, "_CHROMA_IO_RETRY_BASE_SEC", 0.0)

        def _fn():
            raise Exception(
                "Database error: error returned from database: (code: 522) disk I/O error"
            )

        class _NullCtx:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(vs, "_chroma_exclusive", lambda timeout_sec=None: _NullCtx())

        try:
            vs._chroma_retry("collection.add", _fn)
            raise AssertionError("expected TransientChromaError")
        except vs.TransientChromaError as exc:
            assert "522" in str(exc)
    finally:
        if fake is not None:
            sys.modules["app.rag.vectordb.vectorstore"] = fake


def test_harden_chroma_sqlite_uses_delete_journal_on_network_fs(monkeypatch, tmp_path):
    vs, fake = _import_real_vectorstore()
    try:
        import sqlite3

        db_path = tmp_path / "chroma.sqlite3"
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("CREATE TABLE t (id INTEGER)")
            conn.commit()
        finally:
            conn.close()

        monkeypatch.setattr(vs, "persist_dir_uses_network_fs", lambda persist_dir=None: True)
        vs._harden_chroma_sqlite(str(tmp_path))

        conn = sqlite3.connect(db_path)
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        finally:
            conn.close()
        assert str(mode).lower() == "delete"
    finally:
        if fake is not None:
            sys.modules["app.rag.vectordb.vectorstore"] = fake


def test_malformed_sqlite_is_corrupt_not_segment_error():
    vs, fake = _import_real_vectorstore()
    try:
        err = Exception(
            "Query error: Database error: error returned from database: "
            "(code: 11) database disk image is malformed"
        )
        assert vs._is_chroma_corrupt_error(err)
        assert vs._is_chroma_stale_handle_error(err)
        assert not vs._is_chroma_segment_error(err)
        assert not vs._is_chroma_io_error(err)
        log_err = Exception("Error in compaction: Failed to pull logs from the log store")
        assert vs._is_chroma_corrupt_error(log_err)
        assert not vs._is_chroma_segment_error(log_err)
    finally:
        if fake is not None:
            sys.modules["app.rag.vectordb.vectorstore"] = fake


def test_chroma_retry_quarantines_on_malformed_sqlite(monkeypatch):
    vs, fake = _import_real_vectorstore()
    try:
        recovered = []
        monkeypatch.setattr(
            vs,
            "recover_corrupt_chroma_index",
            lambda *, reason="": recovered.append(reason) or True,
        )
        monkeypatch.setattr(vs, "_CHROMA_MAX_ATTEMPTS", 4)

        def _fn():
            raise Exception(
                "Query error: Database error: error returned from database: "
                "(code: 11) database disk image is malformed"
            )

        class _NullCtx:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(vs, "_chroma_exclusive", lambda timeout_sec=None: _NullCtx())

        try:
            vs._chroma_retry("collection.add", _fn)
            raise AssertionError("expected CorruptChromaError")
        except vs.CorruptChromaError as exc:
            assert "malformed" in str(exc).lower() or "code: 11" in str(exc)
        assert len(recovered) == 1
    finally:
        if fake is not None:
            sys.modules["app.rag.vectordb.vectorstore"] = fake


def test_recover_corrupt_chroma_index_quarantines_sqlite_keeps_bm25(
    monkeypatch, tmp_path
):
    vs, fake = _import_real_vectorstore()
    try:
        persist = tmp_path / "chroma"
        persist.mkdir()
        (persist / "bm25").mkdir()
        (persist / "bm25" / "doc.pkl").write_bytes(b"bm25")
        (persist / "chroma.sqlite3").write_bytes(b"this is not a sqlite database")
        segment = persist / "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        segment.mkdir()
        (segment / "data.bin").write_bytes(b"hnsw")

        monkeypatch.setattr(vs.settings, "CHROMA_PERSIST_DIR", str(persist))
        vs._chroma_exclusive_depth = 0
        vs._chroma_client = None

        assert vs._chroma_sqlite_integrity_ok(str(persist)) is False
        assert vs.recover_corrupt_chroma_index(reason="unit-test") is True
        assert not (persist / "chroma.sqlite3").exists()
        assert not segment.exists()
        assert (persist / "bm25" / "doc.pkl").read_bytes() == b"bm25"
        assert vs.chroma_rebuild_needed(str(persist))
        quarantined = list((persist / "quarantine_corrupt").iterdir())
        assert quarantined
        moved = list(quarantined[0].iterdir())
        names = {p.name for p in moved}
        assert "chroma.sqlite3" in names
        assert "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee" in names
    finally:
        if fake is not None:
            sys.modules["app.rag.vectordb.vectorstore"] = fake


def test_query_chunks_returns_empty_on_malformed_sqlite(monkeypatch):
    vs, fake = _import_real_vectorstore()
    try:
        monkeypatch.setattr(
            vs,
            "recover_corrupt_chroma_index",
            lambda *, reason="": True,
        )
        rebuilt = []

        class _FakeRebuild:
            @staticmethod
            def recover_and_requeue_chroma(*, reason="", background_tasks=None):
                rebuilt.append(reason)
                return 1

        monkeypatch.setitem(
            sys.modules,
            "app.services.chroma_rebuild",
            _FakeRebuild,
        )

        class _NullCtx:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(vs, "_chroma_exclusive", lambda timeout_sec=None: _NullCtx())
        monkeypatch.setattr(vs, "get_collection_name", lambda user_id: "user_test")

        client = MagicMock()
        collection = MagicMock()
        collection.query.side_effect = Exception(
            "Query error: Database error: error returned from database: "
            "(code: 11) database disk image is malformed"
        )
        client.get_collection.return_value = collection
        monkeypatch.setattr(vs, "get_chroma_client", lambda: client)
        monkeypatch.setattr(vs, "reset_chroma_client", lambda *, reason="": None)

        assert vs.query_chunks([0.1, 0.2], user_id="u1", top_k=3) == []
        assert rebuilt
    finally:
        if fake is not None:
            sys.modules["app.rag.vectordb.vectorstore"] = fake


def test_harden_chroma_sqlite_keeps_wal_on_local_disk(monkeypatch, tmp_path):
    vs, fake = _import_real_vectorstore()
    try:
        import sqlite3

        db_path = tmp_path / "chroma.sqlite3"
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("CREATE TABLE t (id INTEGER)")
            conn.commit()
        finally:
            conn.close()

        monkeypatch.setattr(vs, "persist_dir_uses_network_fs", lambda persist_dir=None: False)
        vs._harden_chroma_sqlite(str(tmp_path))

        conn = sqlite3.connect(db_path)
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        finally:
            conn.close()
        assert str(mode).lower() == "wal"
    finally:
        if fake is not None:
            sys.modules["app.rag.vectordb.vectorstore"] = fake
