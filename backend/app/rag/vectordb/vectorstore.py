"""
ChromaDB vector store operations (per-user collections).

Verified defaults (config.py):
  CHROMA_PERSIST_DIR = "./data/chroma_db_ollama_nomic"
  Collection metadata uses hnsw:space = "cosine"

Ask-time: ``retriever.retrieve`` → ``query_chunks(query_embedding=..., top_k=20)``.
Index-time: ingestion → ``store_chunks`` → BM25 + embed_documents + collection.add.

Common example question:
  "According to the schedule table, what value applies for the
   stated parameters?"
"""
import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional

from app.config import get_settings


class TransientChromaError(OSError):
    """Retryable Chroma/SQLite I/O fault (lock, short read, stale handle)."""


class CorruptChromaError(Exception):
    """Chroma SQLite image is malformed and the persist dir was rebuilt."""

logger = logging.getLogger(__name__)
settings = get_settings()

_chroma_client = None
# Serialize Chroma SQLite access inside each process. Concurrent query/add
# against PersistentClient frequently surfaces:
#   sqlite3.InternalError: Error executing plan: Internal error: Error finding id
#   Error getting collection with segments: Failed to get segments
#   Error in compaction: ...
_chroma_lock = threading.RLock()
# Nesting depth for `_chroma_exclusive` (guarded by `_chroma_lock`). Nested
# callers must not open a second lock-file FD — that deadlocks on flock/msvcrt.
_chroma_exclusive_depth = 0
# When Celery (or another process) writes vectors, this process's in-memory
# HNSW/SQLite plan goes stale. A generation stamp on disk lets readers reopen
# before the next query instead of waiting to hit "Error finding id".
_client_opened_generation: int = 0
_CHROMA_GENERATION_FILE = ".chroma_generation"
_CHROMA_TRANSIENT_MARKERS = (
    "error finding id",
    "database is locked",
    "disk i/o error",
    "(code: 522)",
    "database disk image is malformed",
    "failed to get segments",
    "error getting collection with segments",
    "error in compaction",
    "failed to apply logs",
    "error reading from metadata segment",
    "error sending backfill request to compactor",
)
# Errors that usually mean the in-process PersistentClient is poisoned and
# must be reopened (not just retried against the same handle).
_CHROMA_STALE_HANDLE_MARKERS = (
    "error finding id",
    "failed to get segments",
    "error getting collection with segments",
    "error in compaction",
    "failed to apply logs",
    "error reading from metadata segment",
    "error sending backfill request to compactor",
    "disk i/o error",
    "(code: 522)",
    "database disk image is malformed",
    "(code: 11)",
    "failed to pull logs from the log store",
)
_CHROMA_MAX_ATTEMPTS = 6
_CHROMA_RETRY_BASE_SEC = 0.05
_CHROMA_FINDING_ID_RETRY_BASE_SEC = 0.2
_CHROMA_IO_RETRY_BASE_SEC = 0.4
# Cap wait when another process holds the Windows msvcrt lock. Ask-time hybrid
# retrieve already falls back to BM25-only if Chroma raises; a 120s hang made
# cold whole-corpus asks look like multi-minute freezes (see Xolair dual-trace).
_CHROMA_LOCK_WAIT_SEC = 15.0
_NETWORK_FS_TYPES = {
    "nfs",
    "nfs4",
    "efs",
    "cifs",
    "smb",
    "smb2",
    "smb3",
    "fuse.efs",
    "lustre",
    "gpfs",
    "ceph",
    "afs",
    "ncpfs",
}
_network_fs_cache: Dict[str, bool] = {}
_CHROMA_REBUILD_STAMP = ".chroma_rebuild_needed"
_CHROMA_KEEP_NAMES = {
    "bm25",
    "quarantine_corrupt",
    ".chroma_access.lock",
    ".chroma_generation",
    _CHROMA_REBUILD_STAMP,
}

# ILLUSTRATIVE ids used only in comments (from a prior UI test session shape;
# not read from the DB by this documentation).
_EX_USER = "user-id"
_EX_DOC = "document-id"
_EX_FILE = "document.pdf"
_EX_Q = (
    "According to the schedule table, what value applies for the stated parameters?"
)


def _is_chroma_transient_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if any(marker in msg for marker in _CHROMA_TRANSIENT_MARKERS):
        return True
    name = type(exc).__name__.lower()
    return name in {"internalerror", "operationalerror"} and (
        "sqlite" in msg or "segment" in msg or "compaction" in msg
    )


def _is_chroma_stale_handle_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in _CHROMA_STALE_HANDLE_MARKERS)


def _is_chroma_io_error(exc: BaseException) -> bool:
    """True for SQLite disk I/O faults such as SQLITE_IOERR_SHORT_READ (522)."""
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "disk i/o error",
            "(code: 522)",
            "sqlite_ioerr",
            "disk i/o",
        )
    )


def is_chroma_io_error(exc: BaseException) -> bool:
    """Public alias used by ingest/Celery retry paths."""
    return _is_chroma_io_error(exc)


def _is_chroma_corrupt_error(exc: BaseException) -> bool:
    """True when Chroma's SQLite/log store is unreadable and must be rebuilt."""
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "database disk image is malformed",
            "(code: 11)",
            "sqlite_corrupt",
            "failed to pull logs from the log store",
        )
    )


def is_chroma_corrupt_error(exc: BaseException) -> bool:
    """Public alias used by ingest/Celery retry paths."""
    return _is_chroma_corrupt_error(exc)


def _is_chroma_segment_error(exc: BaseException) -> bool:
    """True for corrupt/racy local Chroma faults that justify recreate-heal.

    Disk I/O / SQLite 522 is a storage fault, not collection corruption.
    Recreating the collection on 522 truncates files under other open
    handles and makes SHORT_READ more likely. A malformed SQLite image
    needs a full persist-dir rebuild, not a single-collection drop.
    """
    if _is_chroma_io_error(exc) or _is_chroma_corrupt_error(exc):
        return False
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "failed to get segments",
            "error getting collection with segments",
            "error in compaction",
            "failed to apply logs",
            "error reading from metadata segment",
        )
    )


def _generation_path() -> str:
    return os.path.join(settings.CHROMA_PERSIST_DIR, _CHROMA_GENERATION_FILE)


def _read_chroma_generation() -> int:
    path = _generation_path()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return int((handle.read() or "0").strip() or "0")
    except Exception:
        return 0


def bump_chroma_generation(*, reason: str = "") -> int:
    """Advance the on-disk generation so other processes reopen PersistentClient."""
    os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
    path = _generation_path()
    with _chroma_lock:
        next_gen = _read_chroma_generation() + 1
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(str(next_gen))
        os.replace(tmp_path, path)
        logger.info(
            "Bumped Chroma generation to %s%s",
            next_gen,
            f" ({reason})" if reason else "",
        )
        return next_gen


def _decode_mount_path(raw: str) -> str:
    return (
        raw.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def _filesystem_type_for_path(path: str) -> str:
    """Return the Linux mount fstype for ``path``, or '' when unknown."""
    try:
        resolved = os.path.realpath(path)
    except Exception:
        resolved = os.path.abspath(path)
    mountinfo = "/proc/self/mountinfo"
    if not os.path.exists(mountinfo):
        return ""
    best_mount = ""
    best_type = ""
    try:
        with open(mountinfo, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) < 10 or "-" not in parts:
                    continue
                sep = parts.index("-")
                if sep + 1 >= len(parts):
                    continue
                mount_point = _decode_mount_path(parts[4])
                fstype = parts[sep + 1].strip().lower()
                if resolved == mount_point or resolved.startswith(
                    mount_point.rstrip("/") + "/"
                ):
                    if len(mount_point) >= len(best_mount):
                        best_mount = mount_point
                        best_type = fstype
    except Exception as exc:
        logger.debug("Could not read mountinfo for %s: %s", path, exc)
        return ""
    return best_type


def persist_dir_uses_network_fs(persist_dir: Optional[str] = None) -> bool:
    """True when Chroma's persist dir sits on NFS/EFS or is forced via config."""
    target = persist_dir or settings.CHROMA_PERSIST_DIR
    override = str(getattr(settings, "CHROMA_SQLITE_NETWORK_FS", "auto") or "auto")
    normalized = override.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    cached = _network_fs_cache.get(target)
    if cached is not None:
        return cached
    fstype = _filesystem_type_for_path(target)
    is_network = fstype in _NETWORK_FS_TYPES or fstype.startswith("nfs")
    # ECS mounts the shared Chroma volume at /app/data from EFS. If mountinfo
    # is unavailable, still treat that production path as a network filesystem.
    if (
        not is_network
        and not fstype
        and bool(getattr(settings, "is_production", False))
        and str(target).startswith("/app/data")
    ):
        is_network = True
        fstype = "efs-assumed"
    _network_fs_cache[target] = is_network
    if is_network:
        logger.warning(
            "Chroma persist dir %s is on network filesystem %s; "
            "using SQLite DELETE journal (WAL is unsafe on NFS/EFS)",
            target,
            fstype or "unknown",
        )
    return is_network


def _rebuild_stamp_path(persist_dir: Optional[str] = None) -> str:
    return os.path.join(persist_dir or settings.CHROMA_PERSIST_DIR, _CHROMA_REBUILD_STAMP)


def chroma_rebuild_needed(persist_dir: Optional[str] = None) -> bool:
    return os.path.exists(_rebuild_stamp_path(persist_dir))


def clear_chroma_rebuild_stamp(persist_dir: Optional[str] = None) -> None:
    try:
        os.remove(_rebuild_stamp_path(persist_dir))
    except FileNotFoundError:
        pass


def _chroma_sqlite_integrity_ok(persist_dir: str) -> bool:
    """Return False only when SQLite reports a malformed image."""
    db_path = os.path.join(persist_dir, "chroma.sqlite3")
    if not os.path.exists(db_path):
        return True
    try:
        import sqlite3

        conn = sqlite3.connect(db_path, timeout=30.0)
        try:
            rows = conn.execute("PRAGMA integrity_check").fetchall()
        finally:
            conn.close()
        if len(rows) == 1 and str(rows[0][0]).strip().lower() == "ok":
            return True
        logger.error("Chroma integrity_check reported damage for %s: %s", db_path, rows)
        return False
    except Exception as exc:
        msg = str(exc).lower()
        if "locked" in msg or "busy" in msg:
            logger.warning("Chroma integrity check skipped; database busy: %s", exc)
            return True
        if any(
            marker in msg
            for marker in (
                "malformed",
                "corrupt",
                "not a database",
                "code: 11",
            )
        ):
            logger.error("Chroma integrity check failed for %s: %s", db_path, exc)
            return False
        logger.warning(
            "Chroma integrity check inconclusive for %s: %s", db_path, exc
        )
        return True


def _looks_like_chroma_segment_dir(name: str) -> bool:
    parts = name.split("-")
    return len(parts) == 5 and all(parts)


def _quarantine_chroma_index_locked(persist_dir: str, *, reason: str = "") -> str:
    """Move corrupt SQLite + HNSW segment dirs aside. Keep BM25 pickles."""
    import shutil
    from datetime import datetime, timezone

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest_root = os.path.join(persist_dir, "quarantine_corrupt", stamp)
    os.makedirs(dest_root, exist_ok=True)
    moved = []
    for name in os.listdir(persist_dir):
        if name in _CHROMA_KEEP_NAMES:
            continue
        src = os.path.join(persist_dir, name)
        is_sqlite = name.startswith("chroma.sqlite3")
        is_segment = os.path.isdir(src) and _looks_like_chroma_segment_dir(name)
        if not (is_sqlite or is_segment):
            continue
        shutil.move(src, os.path.join(dest_root, name))
        moved.append(name)
    stamp_path = _rebuild_stamp_path(persist_dir)
    with open(stamp_path, "w", encoding="utf-8") as handle:
        handle.write(reason or "corrupt")
    logger.error(
        "Quarantined corrupt Chroma index to %s (%s); moved %s",
        dest_root,
        reason or "corrupt",
        moved,
    )
    return dest_root


def recover_corrupt_chroma_index(*, reason: str = "") -> bool:
    """Close the client and quarantine Chroma files when SQLite is malformed.

    Returns True when a rebuild/quarantine ran. BM25 pickles are preserved so
    lexical search can continue while vectors are re-ingested.
    """
    persist_dir = settings.CHROMA_PERSIST_DIR
    os.makedirs(persist_dir, exist_ok=True)
    with _chroma_exclusive():
        if _chroma_sqlite_integrity_ok(persist_dir) and not chroma_rebuild_needed(persist_dir):
            return False
        reset_chroma_client(reason=reason or "corrupt chroma sqlite")
        if not _chroma_sqlite_integrity_ok(persist_dir):
            _quarantine_chroma_index_locked(persist_dir, reason=reason)
        elif not chroma_rebuild_needed(persist_dir):
            return False
        bump_chroma_generation(reason=reason or "corrupt chroma rebuild")
        return True


def _harden_chroma_sqlite(persist_dir: str, *, switch_journal: bool = True) -> None:
    """Apply SQLite pragmas that match the persist-dir filesystem.

    Local disk keeps WAL for concurrent readers. NFS/EFS cannot safely host
    WAL shared-memory mmaps, which surfaces as SQLite code 522 SHORT_READ.
    """
    db_path = os.path.join(persist_dir, "chroma.sqlite3")
    if not os.path.exists(db_path):
        return
    network_fs = persist_dir_uses_network_fs(persist_dir)
    try:
        import sqlite3

        with sqlite3.connect(db_path, timeout=30.0) as conn:
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("PRAGMA temp_store=MEMORY")
            if network_fs:
                conn.execute("PRAGMA mmap_size=0")
                conn.execute("PRAGMA synchronous=FULL")
                conn.execute("PRAGMA locking_mode=NORMAL")
                if switch_journal:
                    # Checkpoint leftover WAL frames before leaving WAL mode.
                    try:
                        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    except Exception:
                        pass
                    mode = conn.execute("PRAGMA journal_mode=DELETE").fetchone()
                    logger.info(
                        "Chroma SQLite on network FS journal_mode=%s path=%s",
                        (mode[0] if mode else "unknown"),
                        db_path,
                    )
            elif switch_journal:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
            conn.commit()
    except Exception as exc:
        logger.warning("Could not harden Chroma SQLite pragmas: %s", exc)


def _acquire_cross_process_lock(lock_file, timeout_sec: Optional[float] = None) -> str:
    """Acquire an exclusive cross-process lock. Returns backend name or ''."""
    wait_sec = _CHROMA_LOCK_WAIT_SEC if timeout_sec is None else max(0.0, float(timeout_sec))
    # POSIX: flock is reliable across FastAPI + Celery workers on local disk.
    # NFS/EFS lock daemons can stall, so honor the same wait budget as Windows.
    try:
        import fcntl

        deadline = time.time() + wait_sec
        while True:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return "fcntl"
            except BlockingIOError:
                if time.time() >= deadline:
                    raise TimeoutError(
                        f"Chroma cross-process lock not acquired within "
                        f"{wait_sec:.0f}s"
                    )
                time.sleep(0.05)
    except (ImportError, AttributeError):
        pass
    except TimeoutError:
        raise
    except OSError:
        pass

    # Windows: fcntl is missing; msvcrt.locking is required so the API process
    # and Celery do not race the same chroma.sqlite3 (that race surfaces as
    # "Failed to get segments" / "Error in compaction" during ingest).
    try:
        import msvcrt

        if lock_file.tell() == 0:
            lock_file.write(b"0")
            lock_file.flush()
        deadline = time.time() + wait_sec
        while True:
            lock_file.seek(0)
            try:
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
                return "msvcrt"
            except OSError:
                if time.time() >= deadline:
                    raise TimeoutError(
                        f"Chroma cross-process lock not acquired within "
                        f"{wait_sec:.0f}s"
                    )
                time.sleep(0.1)
    except Exception as exc:
        logger.warning(
            "Chroma cross-process lock unavailable (%s); concurrent "
            "API+Celery writes may corrupt the index",
            exc,
        )
    return ""


def _release_cross_process_lock(lock_file, backend: str) -> None:
    if backend == "fcntl":
        try:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
    elif backend == "msvcrt":
        try:
            import msvcrt

            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        except Exception:
            pass


@contextmanager
def _chroma_exclusive(timeout_sec: Optional[float] = None) -> Iterator[None]:
    """Exclusive Chroma section (process lock + cross-process file lock)."""
    global _chroma_exclusive_depth
    with _chroma_lock:
        if _chroma_exclusive_depth > 0:
            # Already hold the cross-process lock on this thread.
            _chroma_exclusive_depth += 1
            try:
                yield
            finally:
                _chroma_exclusive_depth -= 1
            return

        lock_path = os.path.join(settings.CHROMA_PERSIST_DIR, ".chroma_access.lock")
        os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
        # Binary mode required for msvcrt.locking on Windows.
        with open(lock_path, "a+b") as lock_file:
            backend = _acquire_cross_process_lock(
                lock_file,
                timeout_sec=_CHROMA_LOCK_WAIT_SEC if timeout_sec is None else timeout_sec,
            )
            _chroma_exclusive_depth = 1
            try:
                yield
            finally:
                _chroma_exclusive_depth = 0
                _release_cross_process_lock(lock_file, backend)


def reset_chroma_client(*, reason: str = "") -> None:
    """Drop the process-wide PersistentClient so the next call re-opens on disk.

    Needed after concurrent writers (ingest + query) leave a stale HNSW/SQLite
    plan that surfaces as ``Error finding id`` / ``Failed to get segments``.
    A fresh client from another process can query successfully while this
    process's handle is poisoned.
    """
    global _chroma_client, _client_opened_generation
    with _chroma_lock:
        client = _chroma_client
        if client is not None:
            logger.warning(
                "Resetting Chroma PersistentClient%s",
                f" ({reason})" if reason else "",
            )
        _chroma_client = None
        _client_opened_generation = -1
        close = getattr(client, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:
                logger.warning("Chroma PersistentClient close failed: %s", exc)


def _chroma_retry(operation_name: str, fn: Callable[[], Any]) -> Any:
    """Run ``fn`` under the Chroma lock with retries for transient SQLite faults."""
    last_exc: Optional[BaseException] = None
    for attempt in range(1, _CHROMA_MAX_ATTEMPTS + 1):
        try:
            with _chroma_exclusive():
                return fn()
        except Exception as exc:
            last_exc = exc
            if _is_chroma_corrupt_error(exc):
                # A malformed sqlite image cannot be healed by retrying the
                # same handle. Quarantine immediately so ingest cannot write
                # one document into a freshly emptied index while other
                # users' vectors are already gone.
                try:
                    recover_corrupt_chroma_index(
                        reason=f"{operation_name}: {exc}"
                    )
                except Exception as recover_exc:
                    logger.error(
                        "Chroma corrupt-index recover failed during %s: %s",
                        operation_name,
                        recover_exc,
                    )
                raise CorruptChromaError(str(exc)) from exc
            if attempt >= _CHROMA_MAX_ATTEMPTS or not _is_chroma_transient_error(exc):
                if _is_chroma_io_error(exc):
                    raise TransientChromaError(str(exc)) from exc
                raise
            # Stale in-process handle after concurrent ingest: reopen client.
            if _is_chroma_stale_handle_error(exc) or _is_chroma_io_error(exc):
                reset_chroma_client(reason=f"{operation_name} attempt {attempt}")
                delay = (
                    _CHROMA_IO_RETRY_BASE_SEC
                    if _is_chroma_io_error(exc)
                    else _CHROMA_FINDING_ID_RETRY_BASE_SEC
                ) * (2 ** (attempt - 1))
            else:
                delay = _CHROMA_RETRY_BASE_SEC * (2 ** (attempt - 1))
            logger.warning(
                "Chroma %s failed (attempt %s/%s): %s — retrying in %.2fs",
                operation_name,
                attempt,
                _CHROMA_MAX_ATTEMPTS,
                exc,
                delay,
            )
            time.sleep(delay)
    assert last_exc is not None
    if _is_chroma_io_error(last_exc):
        raise TransientChromaError(str(last_exc)) from last_exc
    raise last_exc


def _open_user_collection(user_id: str):
    """get_or_create the per-user collection (caller must hold exclusive lock)."""
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=get_collection_name(user_id),
        metadata={"hnsw:space": "cosine"},
    )


def _recreate_user_collection(user_id: str, *, reason: str = "") -> None:
    """Drop and recreate a broken per-user collection (last-resort heal).

    Used when Chroma reports segment/compaction corruption that retries cannot
    clear. Other documents in this collection must be re-ingested afterward.
    """
    collection_name = get_collection_name(user_id)

    def _recreate():
        client = get_chroma_client()
        try:
            client.delete_collection(name=collection_name)
        except Exception as exc:
            logger.warning(
                "Could not delete broken collection %s before recreate: %s",
                collection_name,
                exc,
            )
        # Ensure the next get_or_create sees a clean client.
        reset_chroma_client(reason=f"recreate:{collection_name}")
        client = get_chroma_client()
        client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    _chroma_retry(f"recreate_collection:{collection_name}", _recreate)
    bump_chroma_generation(reason=reason or f"recreate:{collection_name}")
    reset_chroma_client(reason=reason or f"after recreate:{collection_name}")
    logger.error(
        "Recreated broken Chroma collection %s%s — re-ingest other docs for this user",
        collection_name,
        f" ({reason})" if reason else "",
    )


def _ensure_user_collection(user_id: str):
    """Open the per-user collection; heal segment corruption once if needed."""
    collection_name = get_collection_name(user_id)
    try:
        return _chroma_retry(
            "get_or_create_collection",
            lambda: _open_user_collection(user_id),
        )
    except Exception as exc:
        if not _is_chroma_segment_error(exc):
            raise
        logger.error(
            "Chroma segment error opening %s: %s — recreating collection",
            collection_name,
            exc,
        )
        _recreate_user_collection(
            user_id, reason=f"segment_error:{collection_name}"
        )
        return _chroma_retry(
            "get_or_create_collection_after_recreate",
            lambda: _open_user_collection(user_id),
        )


def get_chroma_client():
    """Return process-wide PersistentClient under settings.CHROMA_PERSIST_DIR.

    Exact example
    -------------
    First call:
      os.makedirs("./data/chroma_db_ollama_nomic", exist_ok=True)
      _chroma_client = chromadb.PersistentClient(path=..., anonymized_telemetry=False)
      log: "ChromaDB initialized at ./data/chroma_db_ollama_nomic"
    Later: return same client.

    Next: get_or_create_collection / get_collection in store/query/delete.
    """
    global _chroma_client, _client_opened_generation

    disk_generation = _read_chroma_generation()
    if (
        _chroma_client is not None
        and _client_opened_generation >= 0
        and disk_generation != _client_opened_generation
    ):
        reset_chroma_client(
            reason=f"generation {_client_opened_generation} -> {disk_generation}"
        )

    if _chroma_client is None:
        with _chroma_exclusive():
            with _chroma_lock:
                disk_generation = _read_chroma_generation()
                if (
                    _chroma_client is not None
                    and _client_opened_generation >= 0
                    and disk_generation != _client_opened_generation
                ):
                    _chroma_client = None
                    _client_opened_generation = -1
                if _chroma_client is None:
                    import chromadb
                    from chromadb.config import Settings as ChromaSettings

                    os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
                    if not _chroma_sqlite_integrity_ok(settings.CHROMA_PERSIST_DIR):
                        recover_corrupt_chroma_index(
                            reason="integrity_check failed on client open"
                        )
                    # Switch WAL → DELETE before the Rust client opens the file.
                    _harden_chroma_sqlite(settings.CHROMA_PERSIST_DIR)

                    _chroma_client = chromadb.PersistentClient(
                        path=settings.CHROMA_PERSIST_DIR,
                        settings=ChromaSettings(anonymized_telemetry=False),
                    )
                    # Do not switch journal mode while PersistentClient is open.
                    _harden_chroma_sqlite(
                        settings.CHROMA_PERSIST_DIR, switch_journal=False
                    )
                    _client_opened_generation = disk_generation
                    logger.info(f"ChromaDB initialized at {settings.CHROMA_PERSIST_DIR}")

    return _chroma_client


def chroma_heartbeat(*, lock_timeout_sec: float = 2.0) -> int:
    """Health-check helper that avoids racing ingest on chroma.sqlite3."""
    try:
        with _chroma_exclusive(timeout_sec=lock_timeout_sec):
            if not _chroma_sqlite_integrity_ok(settings.CHROMA_PERSIST_DIR):
                raise CorruptChromaError("database disk image is malformed")
            client = get_chroma_client()
            return int(client.heartbeat())
    except TimeoutError:
        # Ingest currently holds the lock, so the index is alive.
        client = _chroma_client
        if client is not None:
            return int(client.heartbeat())
        raise


def get_collection_name(user_id: str) -> str:
    """Map user UUID → valid Chroma name (hyphens → underscores, max 63 chars).

    Exact example
    -------------
    IN:  user_id = "f3d989fb-79af-4fe2-9360-12b06772348c"
    OUT: "user_f3d989fb_79af_4fe2_9360_12b06772348c"

    Isolates every user's vectors so query_chunks never crosses accounts.
    """
    # ChromaDB collection names must be 3-63 chars, alphanumeric + underscores
    clean_id = user_id.replace("-", "_")
    name = f"user_{clean_id}"
    # Truncate if too long
    return name[:63]


def _chunk_metadata(
    chunk: Dict[str, Any], filename: str, document_id: str
) -> Dict[str, Any]:
    """Flatten chunk metadata to Chroma-safe scalars (no nested dicts)."""
    metadata: Dict[str, Any] = {
        "text": chunk["text"],
        "filename": filename,
        "document_id": document_id,
        "page": chunk["page"],
        "chunk_index": chunk["chunk_index"],
        "chunk_type": chunk.get("chunk_type", "text"),
    }
    for key in (
        "page_start",
        "page_end",
        "section",
        "subsection",
        "caption",
        "table_title",
        "content_type",
        "extraction_method",
        "ocr_confidence",
        "table_part",
        "table_index",
        "table_id",
        "section_id",
        "parent_section_id",
        "section_level",
        "section_path",
        "source_block_ids",
        "table_ids",
        "index_version",
        "token_count",
        "index_kind",
        "row_index",
    ):
        value = chunk.get(key)
        if value not in (None, ""):
            metadata[key] = value
    # Prefer caption from table_json when the chunk dict omitted it.
    if not metadata.get("caption"):
        raw_tj = chunk.get("table_json")
        try:
            if isinstance(raw_tj, str) and raw_tj.strip():
                parsed = json.loads(raw_tj)
            elif isinstance(raw_tj, dict):
                parsed = raw_tj
            else:
                parsed = None
            if isinstance(parsed, dict):
                cap = str(parsed.get("caption") or parsed.get("table_title") or "").strip()
                if cap:
                    metadata["caption"] = cap[:2000]
        except Exception:
            pass
    if chunk.get("table_needs_verification"):
        metadata["table_needs_verification"] = True
    for key in ("bbox", "table_json", "layout_metadata"):
        value = chunk.get(key)
        if value in (None, ""):
            continue
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        metadata[key] = value
    if chunk.get("is_image"):
        metadata["is_image"] = True
        metadata["image_caption"] = chunk.get("image_caption", "")
    return metadata


def store_chunks(
    chunks: List[Dict[str, Any]],
    document_id: str,
    filename: str,
    user_id: str,
    on_progress: Optional[Callable[[int, int], None]] = None,
    *,
    resume_from_batch: int = 0,
    batch_size: int = 50,
    on_batch_committed: Optional[Callable[[int, int], None]] = None,
    _segment_heal_attempted: bool = False,
) -> int:
    """Embed + upsert chunks into Chroma; rebuild BM25 for the same document.

    Args:
        chunks: Dicts with at least text, page, chunk_index (from chunker).
        document_id / filename / user_id: ownership + metadata.
        on_progress: Optional callback ``(stored_count, total_count)`` after each batch.
        resume_from_batch: Skip the first N committed batches (pause/resume).
        batch_size: Embedding / Chroma write batch size.
        on_batch_committed: Optional ``(batches_done, total_batches)`` after each
            successful Chroma write — used for ingest checkpoints.
        _segment_heal_attempted: Internal — prevents infinite recreate loops.

    Returns:
        Number of chunks represented in the final index (len(chunks)).
    """
    if not chunks:
        return 0

    # Generate captions for any extracted images before embedding.
    try:
        from app.rag.ingestion.vision import generate_captions_for_chunks

        generate_captions_for_chunks(chunks)
    except Exception as e:
        logger.warning(f"Could not generate image captions: {e}")

    from app.rag.embeddings.embeddings import embed_texts, get_embedding_model

    embedding_model = get_embedding_model()
    collection_name = get_collection_name(user_id)

    # Ensure stable chunk_index for id generation / resume.
    for idx, chunk in enumerate(chunks):
        if chunk.get("chunk_index") is None:
            chunk["chunk_index"] = idx

    texts = [chunk["text"] for chunk in chunks]
    ids = [f"{document_id}_{chunk['chunk_index']}" for chunk in chunks]
    metadatas = [_chunk_metadata(chunk, filename, document_id) for chunk in chunks]

    batch_size = max(1, int(batch_size or 50))
    total_batches = (len(texts) + batch_size - 1) // batch_size
    start_batch = max(0, min(int(resume_from_batch or 0), total_batches))

    # Ensure the collection can be opened before embedding work is wasted.
    # Heals "Error getting collection with segments: Failed to get segments".
    _ensure_user_collection(user_id)

    # Fresh run: wipe prior vectors only once, before the first new batch write.
    # Resume: keep already-written batches and append the remainder.
    wiped = start_batch > 0

    total_stored = start_batch * batch_size
    if total_stored > len(texts):
        total_stored = len(texts)

    for batch_idx in range(start_batch, total_batches):
        i = batch_idx * batch_size
        batch_texts = texts[i : i + batch_size]
        batch_ids = ids[i : i + batch_size]
        batch_metadatas = metadatas[i : i + batch_size]

        # Content-hash + model cache avoids regenerating unchanged chunks.
        embeddings = embed_texts(batch_texts)

        if not wiped:
            delete_document_chunks(document_id, user_id)
            wiped = True

        def _add_batch(
            _ids=batch_ids,
            _embeddings=embeddings,
            _metadatas=batch_metadatas,
            _docs=batch_texts,
        ):
            collection = _open_user_collection(user_id)
            # Prefer upsert so a resumed overlapping batch is idempotent.
            add_fn = getattr(collection, "upsert", None) or collection.add
            add_fn(
                ids=_ids,
                embeddings=_embeddings,
                metadatas=_metadatas,
                documents=_docs,
            )

        try:
            _chroma_retry("collection.add", _add_batch)
        except Exception as exc:
            if _segment_heal_attempted or not _is_chroma_segment_error(exc):
                raise
            logger.error(
                "Chroma segment error during add for %s: %s — recreating and rewriting from batch 0",
                collection_name,
                exc,
            )
            _recreate_user_collection(
                user_id, reason=f"add_segment_error:{document_id}"
            )
            # Collection was wiped; rewrite every batch including earlier ones.
            return store_chunks(
                chunks,
                document_id,
                filename,
                user_id,
                on_progress=on_progress,
                resume_from_batch=0,
                batch_size=batch_size,
                on_batch_committed=on_batch_committed,
                _segment_heal_attempted=True,
            )
        total_stored = min(len(texts), total_stored + len(batch_texts))
        batches_done = batch_idx + 1
        if on_progress:
            on_progress(total_stored, len(texts))
        if on_batch_committed:
            on_batch_committed(batches_done, total_batches)

    # Rebuild BM25 only after all batches are present.
    from app.rag.retrieval.bm25 import store_bm25_index
    try:
        store_bm25_index(chunks, document_id, filename, user_id)
    except Exception as e:
        logger.error(f"Could not build BM25 index: {e}")

    # Force this process + sibling API/Celery processes to reopen PersistentClient
    # so ask-time queries do not hit a stale HNSW plan ("Error finding id").
    bump_chroma_generation(reason=f"store_chunks:{document_id}")
    reset_chroma_client(reason=f"after store_chunks:{document_id}")

    logger.info(
        "Stored %s chunks for document %s (resumed_from_batch=%s)",
        len(texts),
        document_id,
        start_batch,
    )
    return len(texts)


def query_chunks(
    query_embedding: List[float],
    user_id: str,
    document_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
    top_k: int = 10,
    filters: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Semantic search: nearest neighbors to ``query_embedding`` in the user collection.

    Filtering:
        Legacy ``document_id`` / ``document_ids`` remain supported.
        Optional ``filters`` (MetadataFilter) adds chunk-level Chroma ``where``
        clauses (chunk_type, page, table_id, …). Section *contains* cannot be
        expressed in Chroma; those queries over-fetch then post-filter before
        returning top_k so eligibility is not applied after truncation of a
        small candidate set.

    Score transform:
        ``score = round(1 - distance, 4)`` (higher = more similar).
    """
    from app.rag.retrieval.metadata_filters import (
        from_document_scope,
        merge_filters,
        needs_post_filter,
        to_chroma_where,
        chunk_matches,
    )

    collection_name = get_collection_name(user_id)

    scope = from_document_scope(document_id, document_ids, source="explicit")
    mf = merge_filters(filters, scope) if filters is not None else scope
    where_filter = to_chroma_where(mf)

    # Over-fetch when post-filter is required (e.g. section contains).
    fetch_k = top_k
    post = needs_post_filter(mf)
    if post:
        fetch_k = max(top_k * 5, top_k)

    def _query():
        client = get_chroma_client()
        try:
            collection = client.get_collection(name=collection_name)
        except Exception:
            return None
        # ChromaDB always returns ids; do not pass "ids" in include (1.x rejects it).
        return collection.query(
            query_embeddings=[query_embedding],
            n_results=fetch_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

    try:
        results = _chroma_retry("collection.query", _query)
    except Exception as exc:
        msg = str(exc).lower()
        if "not found" in msg:
            logger.warning(f"Collection {collection_name} not found")
            return []
        # Soft-fail so hybrid retrieve can continue with BM25 instead of
        # surfacing "Error finding id" as a hard chat error.
        if (
            _is_chroma_corrupt_error(exc)
            or isinstance(exc, CorruptChromaError)
        ):
            try:
                from app.services.chroma_rebuild import recover_and_requeue_chroma

                recover_and_requeue_chroma(reason=str(exc)[:200])
            except Exception:
                logger.exception(
                    "Chroma rebuild requeue failed after query corruption"
                )
            logger.error(
                "Chroma query hit a malformed index for %s: %s — returning []",
                collection_name,
                exc,
            )
            reset_chroma_client(reason="query_chunks corrupt-fail")
            return []
        if _is_chroma_transient_error(exc):
            logger.error(
                "Chroma query exhausted retries for %s: %s — returning []",
                collection_name,
                exc,
            )
            reset_chroma_client(reason="query_chunks soft-fail")
            return []
        raise

    if results is None:
        logger.warning(f"Collection {collection_name} not found")
        return []

    # ── Format results ───────────────────────────────
    chunks = []
    if results and results["documents"] and results["documents"][0]:
        for i, doc in enumerate(results["documents"][0]):
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            distance = results["distances"][0][i] if results["distances"] else 0
            chunk_id = results["ids"][0][i] if results.get("ids") and len(results["ids"]) > 0 else None

            # Convert cosine distance to similarity score (0-1)
            similarity = 1 - distance

            chunk = {
                "id": chunk_id,
                "text": doc,
                "filename": metadata.get("filename", ""),
                "document_id": metadata.get("document_id", ""),
                "page": metadata.get("page", 1),
                "chunk_type": metadata.get("chunk_type", "text"),
                "bbox": metadata.get("bbox", ""),
                "score": round(similarity, 4),
            }
            for key in (
                "page_start",
                "page_end",
                "section",
                "subsection",
                "caption",
                "table_title",
                "content_type",
                "extraction_method",
                "ocr_confidence",
                "table_part",
                "table_index",
                "table_id",
                "chunk_index",
                "table_json",
                "layout_metadata",
                "is_image",
                "image_caption",
                "section_id",
                "parent_section_id",
                "section_level",
                "section_path",
                "source_block_ids",
                "table_ids",
                "index_version",
                "token_count",
                "index_kind",
                "row_index",
                "table_needs_verification",
            ):
                if key in metadata and metadata[key] not in (None, ""):
                    chunk[key] = metadata[key]
            chunks.append(chunk)

    # Apply non-pushable eligibility (e.g. section contains) before truncating.
    if post and mf is not None and not mf.is_empty():
        chunks = [c for c in chunks if chunk_matches(c, mf)]
    return chunks[:top_k]


def get_chunks_by_ids(user_id: str, chunk_ids: List[str]) -> List[Dict[str, Any]]:
    """Fetch stored chunks by Chroma ids (used for adjacent-table expansion)."""
    if not chunk_ids:
        return []
    collection_name = get_collection_name(user_id)
    unique_ids = []
    seen = set()
    for cid in chunk_ids:
        text = str(cid)
        if text and text not in seen:
            seen.add(text)
            unique_ids.append(text)

    def _get():
        client = get_chroma_client()
        try:
            collection = client.get_collection(name=collection_name)
        except Exception:
            return None
        return collection.get(
            ids=unique_ids,
            include=["documents", "metadatas"],
        )

    try:
        results = _chroma_retry("collection.get_by_ids", _get)
    except Exception as exc:
        logger.debug("get_chunks_by_ids failed: %s", exc)
        return []
    if not results or not results.get("ids"):
        return []

    chunks: List[Dict[str, Any]] = []
    ids = results.get("ids") or []
    docs = results.get("documents") or []
    metas = results.get("metadatas") or []
    for i, chunk_id in enumerate(ids):
        metadata = metas[i] if i < len(metas) and metas[i] else {}
        text = docs[i] if i < len(docs) else ""
        chunk = {
            "id": chunk_id,
            "text": text or "",
            "filename": metadata.get("filename", ""),
            "document_id": metadata.get("document_id", ""),
            "page": metadata.get("page", 1),
            "chunk_type": metadata.get("chunk_type", "text"),
            "bbox": metadata.get("bbox", ""),
            "score": 0.0,
        }
        for key in (
            "page_start",
            "page_end",
            "section",
            "subsection",
            "caption",
            "table_title",
            "content_type",
            "extraction_method",
            "chunk_index",
            "table_id",
            "table_json",
            "layout_metadata",
            "section_id",
            "parent_section_id",
            "section_level",
            "section_path",
            "source_block_ids",
            "table_ids",
            "index_version",
            "token_count",
            "index_kind",
            "row_index",
            "table_needs_verification",
        ):
            if key in metadata and metadata[key] not in (None, ""):
                chunk[key] = metadata[key]
        chunks.append(chunk)
    return chunks


def delete_document_chunks(document_id: str, user_id: str):
    """Delete BM25 pickle + all Chroma ids where metadata.document_id matches.

    Exact example
    -------------
    delete_document_chunks(_EX_DOC, _EX_USER)
      → delete_bm25_index(...)
      → collection.get(where={"document_id": {"$eq": _EX_DOC}}) → delete(ids=...)
    """
    collection_name = get_collection_name(user_id)

    try:
        from app.rag.retrieval.bm25 import delete_bm25_index
        delete_bm25_index(document_id, user_id)
    except Exception as e:
        logger.warning(f"Error deleting BM25 index: {e}")

    def _delete_doc_vectors():
        client = get_chroma_client()
        collection = client.get_collection(name=collection_name)
        results = collection.get(
            where={"document_id": {"$eq": document_id}},
            include=[],
        )
        if results["ids"]:
            collection.delete(ids=results["ids"])
            return len(results["ids"])
        return 0

    try:
        deleted = _chroma_retry("collection.delete", _delete_doc_vectors)
        if deleted:
            logger.info(f"Deleted {deleted} chunks for document {document_id}")
            bump_chroma_generation(reason=f"delete_chunks:{document_id}")
            reset_chroma_client(reason=f"after delete_chunks:{document_id}")
    except Exception as e:
        if _is_chroma_segment_error(e):
            # Broken segment index — empty recreate so the subsequent upsert can
            # proceed. Other docs for this user need re-ingest.
            logger.error(
                "Chroma segment error deleting %s from %s: %s — recreating collection",
                document_id,
                collection_name,
                e,
            )
            try:
                _recreate_user_collection(
                    user_id, reason=f"delete_segment_error:{document_id}"
                )
            except Exception as recreate_exc:
                logger.error(
                    "Failed to recreate collection %s after segment error: %s",
                    collection_name,
                    recreate_exc,
                )
        else:
            logger.warning(f"Error deleting chunks: {e}")


def delete_user_collection(user_id: str):
    """Wipe all BM25 indexes and the entire Chroma collection for one user."""
    collection_name = get_collection_name(user_id)

    try:
        from app.rag.retrieval.bm25 import delete_user_bm25_indexes
        delete_user_bm25_indexes(user_id)
    except Exception as e:
        logger.warning(f"Error deleting user BM25 indexes: {e}")

    def _delete_collection():
        client = get_chroma_client()
        client.delete_collection(name=collection_name)

    try:
        _chroma_retry("delete_collection", _delete_collection)
        logger.info(f"Deleted collection {collection_name}")
    except Exception as e:
        logger.warning(f"Error deleting collection: {e}")


# =============================================================================
# PIPELINE FLOW WITH EXACT EXAMPLE
# =============================================================================
#
# A. Actual input into query_chunks (ask path)
#    query_embedding: List[float]  # len 768 from embeddings.embed_query(_EX_Q)
#    user_id: str = "f3d989fb-..."           # ILLUSTRATIVE session user
#    document_id: str | None = "8c57d30c-..." # single selected PDF
#    top_k: int = 20                         # VERIFIED TOP_K_RETRIEVAL default
#
# B. Execution
#    get_chroma_client()
#    get_collection_name(user_id) → "user_f3d989fb_79af_..."
#    where_filter = {"document_id": {"$eq": document_id}}
#    collection.query(query_embeddings=[query_embedding], n_results=20, where=...)
#    for each hit: score = round(1 - distance, 4)
#
# C. Before → after
#    BEFORE: dense query vector only
#    AFTER:  list[dict] with id, text, filename, document_id, page, chunk_type,
#            bbox, score  (semantic ranking — paraphrases can match)
#
# D. Contrast with BM25 (next parallel call in retrieve):
#    Vector: meaning similarity in embedding space
#    BM25:   exact token overlap after tokenize()
#
# Next: retriever.rrf_merge(vector_results, bm25_results, k=60)
# =============================================================================
