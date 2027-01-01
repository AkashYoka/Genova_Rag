"""Persist terminology embeddings in SQLite and a dedicated Chroma collection."""

from __future__ import annotations

import logging
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import chain
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

from app.meddra import db
from app.meddra.config import get_settings
from app.meddra.embeddings import Embedder, blob_to_vector, vector_to_blob

logger = logging.getLogger(__name__)
RECOVERY_DELAYS = (10, 20, 40) + (60,) * 27


def _chroma_collection(version: str, provider: str, dim: int):
    try:
        import chromadb
    except Exception as exc:  # pragma: no cover - optional at runtime
        logger.warning("Chroma unavailable: %s", exc)
        return None
    settings = get_settings()
    Path(settings.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
    name = f"meddra_coding_{version.replace('.', '_')}_{provider}_{dim}"
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def generate_embeddings(
    release_id: int,
    version: str,
    levels: tuple[str, ...] = ("PT", "LLT"),
    limit: int | None = None,
    batch_size: int = 128,
    provider: str | None = None,
    resume: bool = False,
) -> dict:
    embedder = Embedder(provider)
    mixed = db.query(
        "SELECT provider, dim, COUNT(*) AS n FROM embeddings WHERE release_id = ? GROUP BY provider, dim",
        (release_id,),
    )
    incompatible = any(row["provider"] != embedder.provider or int(row["dim"]) != embedder.dim for row in mixed)
    if not resume or incompatible:
        if incompatible:
            logger.warning("Clearing incompatible embeddings before %s/%s generation", embedder.provider, embedder.dim)
        db.execute("DELETE FROM embeddings WHERE release_id = ?", (release_id,))
        resume = False
    placeholders = ",".join("?" for _ in levels)
    sql = f"""
        SELECT chunk_id, term_code, term_level, embedding_text
        FROM chunks
        WHERE release_id = ? AND term_level IN ({placeholders})
        ORDER BY CASE term_level
            WHEN 'SOC' THEN 0 WHEN 'HLGT' THEN 1 WHEN 'HLT' THEN 2
            WHEN 'PT' THEN 3 ELSE 4 END, term_code
    """
    rows = db.query(sql, (release_id, *levels))
    if resume:
        done = {
            row["chunk_id"]
            for row in db.query("SELECT chunk_id FROM embeddings WHERE release_id = ?", (release_id,))
        }
        rows = [row for row in rows if row["chunk_id"] not in done]
    if limit:
        rows = rows[:limit]
    collection = _chroma_collection(version, embedder.provider, embedder.dim)
    if collection is not None and not resume:
        try:
            existing = collection.get()
            if existing and existing.get("ids"):
                collection.delete(ids=existing["ids"])
        except Exception:
            pass

    if collection is not None and resume:
        collection = _sync_chroma(collection, release_id, version)
    if embedder.provider == "bedrock":
        return _generate_bedrock(release_id, version, levels, rows, batch_size, embedder, collection)

    stored = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        last_error = None
        vectors = None
        for attempt in range(1, 4):
            try:
                vectors = embedder.embed_documents([row["embedding_text"] for row in batch])
                break
            except Exception as exc:
                last_error = exc
                logger.warning("Embedding batch failed on attempt %s: %s", attempt, exc)
        if vectors is None:
            raise RuntimeError(f"Embedding batch failed after retries: {last_error}")
        db.executemany(
            "INSERT INTO embeddings(chunk_id, release_id, provider, dim, vector) VALUES (?, ?, ?, ?, ?)",
            [
                (row["chunk_id"], release_id, embedder.provider, len(vector), vector_to_blob(vector))
                for row, vector in zip(batch, vectors)
            ],
        )
        if collection is not None:
            try:
                collection.add(
                    ids=[row["chunk_id"] for row in batch],
                    embeddings=vectors,
                    documents=[row["embedding_text"] for row in batch],
                    metadatas=[
                        {"term_code": row["term_code"], "term_level": row["term_level"], "release": version}
                        for row in batch
                    ],
                )
            except Exception as exc:
                logger.warning("Chroma add skipped: %s", exc)
                collection = None
        stored += len(batch)
        logger.info("Embedded %s / %s terminology chunks", stored, len(rows))
        print(f"Embedded {stored} / {len(rows)}", flush=True)
    return {"provider": embedder.provider, "stored": stored, "levels": list(levels)}


def _sync_chroma(collection, release_id: int, version: str):
    """Restore Chroma entries if a previous run stopped between the two stores."""
    try:
        total = db.query_one("SELECT COUNT(*) AS n FROM embeddings WHERE release_id = ?", (release_id,))["n"]
        if collection.count() == total:
            return collection
        present = set()
        offset = 0
        while True:
            ids = collection.get(limit=5000, offset=offset, include=[]).get("ids") or []
            if not ids:
                break
            present.update(ids)
            offset += len(ids)
        missing = [
            row["chunk_id"]
            for row in db.query("SELECT chunk_id FROM embeddings WHERE release_id = ?", (release_id,))
            if row["chunk_id"] not in present
        ]
        for start in range(0, len(missing), 256):
            part = missing[start : start + 256]
            marks = ",".join("?" for _ in part)
            records = db.query(
                f"""SELECT e.chunk_id, e.vector, c.embedding_text, c.term_code, c.term_level
                    FROM embeddings e JOIN chunks c ON c.chunk_id = e.chunk_id
                    WHERE e.release_id = ? AND e.chunk_id IN ({marks})""",
                (release_id, *part),
            )
            _write_chroma(
                collection,
                records,
                [blob_to_vector(record["vector"]).tolist() for record in records],
                version,
            )
        if missing:
            logger.info("Restored %s embeddings to Chroma", len(missing))
    except Exception as exc:
        logger.warning("Chroma synchronization failed: %s", exc)
    return collection


def _write_chroma(collection, rows, vectors, version: str) -> None:
    if rows:
        collection.upsert(
            ids=[row["chunk_id"] for row in rows],
            embeddings=vectors,
            documents=[row["embedding_text"] for row in rows],
            metadatas=[
                {"term_code": row["term_code"], "term_level": row["term_level"], "release": version}
                for row in rows
            ],
        )


def _is_transient_embedding_error(exc: Exception) -> bool:
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code", "")
        return code not in {
            "AccessDeniedException", "UnrecognizedClientException",
            "ExpiredTokenException", "ValidationException",
            "ResourceNotFoundException",
        }
    return isinstance(exc, (RuntimeError, BotoCoreError, TimeoutError, OSError))


def _generate_bedrock(release_id, version, levels, rows, batch_size, embedder, collection) -> dict:
    """Keep workers busy and persist completed vectors without waiting for a whole batch."""
    from app.meddra.aws_iam import bedrock_embedding_client

    bedrock_embedding_client()
    iterator = iter(rows)
    pending = {}
    completed = []
    stored = 0
    reported = 0
    last_flush = time.monotonic()
    flush_size = max(1, min(batch_size, 32))
    pool = ThreadPoolExecutor(max_workers=embedder.workers)

    def fill() -> None:
        while len(pending) < embedder.workers * 2:
            row = next(iterator, None)
            if row is None:
                break
            pending[pool.submit(embedder._bedrock_one, row["embedding_text"])] = row

    def flush() -> None:
        nonlocal stored, reported, last_flush
        if not completed:
            return
        batch = [row for row, _ in completed]
        vectors = [vector for _, vector in completed]
        db.executemany(
            "INSERT INTO embeddings(chunk_id, release_id, provider, dim, vector) VALUES (?, ?, ?, ?, ?)",
            [
                (row["chunk_id"], release_id, embedder.provider, len(vector), vector_to_blob(vector))
                for row, vector in completed
            ],
        )
        completed.clear()
        stored += len(batch)
        last_flush = time.monotonic()
        if collection is not None:
            try:
                _write_chroma(collection, batch, vectors, version)
            except Exception as exc:
                logger.warning("Chroma write failed; SQLite vectors are saved: %s", exc)
        if stored - reported >= batch_size or stored == len(rows):
            logger.info("Embedded %s / %s terminology chunks", stored, len(rows))
            print(f"Embedded {stored} / {len(rows)}", flush=True)
            reported = stored

    deferred = []
    consecutive_failures = 0

    def collect(future) -> None:
        nonlocal consecutive_failures
        row = pending.pop(future)
        try:
            vector = future.result()
        except Exception as exc:
            if not _is_transient_embedding_error(exc):
                raise
            deferred.append(row)
            consecutive_failures += 1
            return
        completed.append((row, vector))
        consecutive_failures = 0

    def recover() -> None:
        nonlocal iterator, consecutive_failures
        # Finish and save requests already submitted before probing the service.
        while pending:
            done, _ = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
            for future in done:
                collect(future)
            flush()
        flush()
        if not deferred:
            return

        probe = deferred[0]
        last_error = None
        for attempt, delay in enumerate(RECOVERY_DELAYS, start=1):
            logger.warning(
                "Pausing indexing for %s seconds; %s chunks deferred (recovery attempt %s / %s)",
                delay, len(deferred), attempt, len(RECOVERY_DELAYS),
            )
            time.sleep(delay)
            clear = getattr(bedrock_embedding_client, "cache_clear", None)
            if clear:
                old_client = bedrock_embedding_client()
                clear()
                try:
                    old_client.close()
                except Exception:
                    pass
            try:
                vector = embedder._bedrock_one(probe["embedding_text"])
            except Exception as exc:
                if not _is_transient_embedding_error(exc):
                    raise
                last_error = exc
                continue
            completed.append((probe, vector))
            deferred.pop(0)
            flush()
            iterator = chain(list(deferred), iterator)
            deferred.clear()
            consecutive_failures = 0
            logger.info("Bedrock indexing recovered")
            return
        raise RuntimeError(f"Bedrock indexing stopped after recovery attempts: {last_error}") from last_error

    try:
        fill()
        while pending or deferred:
            if not pending:
                recover()
                fill()
                continue
            done, _ = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
            for future in done:
                collect(future)
            if consecutive_failures >= 3:
                recover()
            fill()
            if len(completed) >= flush_size or (completed and time.monotonic() - last_flush >= 2):
                flush()
        flush()
    except BaseException:
        for future in pending:
            future.cancel()
        # Save requests that are still running before exiting.
        wait([future for future in pending if not future.cancelled()])
        raise
    finally:
        # Preserve successful requests even when another request fails.
        try:
            for future, row in list(pending.items()):
                if future.done() and not future.cancelled() and future.exception() is None:
                    completed.append((row, future.result()))
                    pending.pop(future)
            flush()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    if collection is not None:
        _sync_chroma(collection, release_id, version)
    return {"provider": embedder.provider, "stored": stored, "levels": list(levels)}


def load_embedding_matrix(release_id: int) -> tuple[list[str], list[str], list[str], object]:
    import numpy as np

    rows = db.query(
        """
        SELECT e.chunk_id, e.vector, c.term_code, c.term_level
        FROM embeddings e
        JOIN chunks c ON c.chunk_id = e.chunk_id
        WHERE e.release_id = ?
        """,
        (release_id,),
    )
    if not rows:
        return [], [], [], None
    ids = [row["chunk_id"] for row in rows]
    codes = [row["term_code"] for row in rows]
    levels = [row["term_level"] for row in rows]
    matrix = np.vstack([blob_to_vector(row["vector"]) for row in rows])
    return ids, codes, levels, matrix
