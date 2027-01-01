"""Save uploaded MedDRA ASCII files and rebuild the terminology store."""

from __future__ import annotations

import logging
import shutil
import threading
from pathlib import Path
from typing import Any, Iterable

from app.meddra.config import get_settings
from app.meddra.hierarchy import active_release
from app.meddra.index_embeddings import generate_embeddings
from app.meddra.ingest import IngestError, ingest_meddra
from app.meddra.meddra_parser import REQUIRED_FILES, MedDRAParseError
from app.meddra.retrieval import clear_cache

logger = logging.getLogger(__name__)

INGEST_MAX_BYTES = 80 * 1024 * 1024
_EMBED_LOCK = threading.Lock()
_EMBED_STATE: dict[str, Any] = {"status": "idle"}


def ingest_status() -> dict[str, Any]:
    release = None
    try:
        current = active_release()
        release = {
            "version": current["version"],
            "language": current["language"],
            "imported_at": current["imported_at"],
            "status": current["status"],
        }
    except LookupError:
        release = None
    with _EMBED_LOCK:
        embed = dict(_EMBED_STATE)
    return {"release": release, "embeddings": embed}


def save_uploads(
    archive_name: str | None,
    archive_bytes: bytes | None,
    files: Iterable[tuple[str, bytes]],
) -> Path:
    settings = get_settings()
    dest = Path(settings.DATA_DIR) / "upload_source"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    total = 0
    if archive_bytes is not None:
        name = Path(archive_name or "meddra.zip").name
        if not name.lower().endswith(".zip"):
            raise MedDRAParseError("Upload a .zip of the official MedDRA ASCII files.")
        total += len(archive_bytes)
        if total > INGEST_MAX_BYTES:
            raise MedDRAParseError("The MedDRA upload exceeds the 80 MB limit.")
        zip_path = dest / "meddra.zip"
        zip_path.write_bytes(archive_bytes)
        return zip_path

    saved = 0
    allowed = set(REQUIRED_FILES)
    for filename, content in files:
        name = Path(filename or "").name
        if name not in allowed:
            continue
        total += len(content)
        if total > INGEST_MAX_BYTES:
            raise MedDRAParseError("The MedDRA upload exceeds the 80 MB limit.")
        (dest / name).write_bytes(content)
        saved += 1
    if saved == 0:
        raise MedDRAParseError("Upload a MedDRA ZIP or the 14 official .asc files.")
    missing = [name for name in REQUIRED_FILES if not (dest / name).exists()]
    if missing:
        raise MedDRAParseError(f"Missing MedDRA files: {', '.join(missing)}")
    return dest


def run_ingest(source: Path, embed: bool = True) -> dict[str, Any]:
    report = ingest_meddra(source)
    clear_cache()
    if embed:
        _start_embeddings(int(report["release_id"]), str(report["version"]))
        report["embeddings"] = {"status": "started"}
    else:
        report["embeddings"] = {"status": "skipped"}
    return report


def _start_embeddings(release_id: int, version: str) -> None:
    with _EMBED_LOCK:
        if _EMBED_STATE.get("status") == "running":
            return
        _EMBED_STATE.clear()
        _EMBED_STATE.update({"status": "running", "release_id": release_id, "version": version})

    def worker() -> None:
        try:
            result = generate_embeddings(
                release_id,
                version,
                levels=("SOC", "HLGT", "HLT", "PT", "LLT"),
                resume=True,
            )
            clear_cache()
            with _EMBED_LOCK:
                _EMBED_STATE.clear()
                _EMBED_STATE.update({"status": "ready", "release_id": release_id, "version": version, "result": result})
        except Exception as exc:
            logger.exception("MedDRA embedding rebuild failed")
            with _EMBED_LOCK:
                _EMBED_STATE.clear()
                _EMBED_STATE.update({"status": "failed", "release_id": release_id, "error": str(exc)})

    threading.Thread(target=worker, name="meddra-embed", daemon=True).start()


__all__ = ["INGEST_MAX_BYTES", "IngestError", "MedDRAParseError", "ingest_status", "run_ingest", "save_uploads"]
