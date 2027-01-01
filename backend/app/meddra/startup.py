"""Initialize the MedDRA store and ingest the official ASCII release when needed."""

from __future__ import annotations

import logging
from pathlib import Path

from app.meddra.config import get_settings
from app.meddra.db import init_db
from app.meddra.hierarchy import active_release

logger = logging.getLogger(__name__)


def startup_meddra() -> None:
    settings = get_settings()
    if not settings.MEDDRA_ENABLED:
        logger.info("MedDRA module disabled")
        return
    init_db()
    from app.meddra.ingest import repair_smq_metadata
    from app.meddra.mapping_jobs import recover_interrupted
    from app.meddra.rag_settings import seed_defaults
    from app.meddra.access import seed_default_grants
    from app.meddra.aws_iam import load_iam_environment

    repair_smq_metadata()
    recover_interrupted()
    seed_defaults()
    seed_default_grants()
    load_iam_environment()

    try:
        release = active_release()
        logger.info("MedDRA release ready: %s %s", release["version"], release["language"])
        return
    except LookupError:
        pass

    if not settings.MEDDRA_AUTO_INGEST:
        logger.warning("MedDRA is not ingested. Run: python -m app.meddra.cli ingest")
        return

    source = Path(settings.MEDDRA_SOURCE_PATH)
    if not source.exists():
        logger.warning(
            "MedDRA is not ready. Copy the official ASCII files to %s "
            "or copy a prepared meddra_coding.db to %s/meddra_coding.db",
            source,
            settings.DATA_DIR,
        )
        return
    try:
        from app.meddra.ingest import ingest_meddra

        report = ingest_meddra(source)
        logger.info(
            "MedDRA ingest complete version=%s chunks=%s",
            report.get("version"),
            (report.get("counts") or {}).get("chunks"),
        )
    except Exception:
        logger.exception("MedDRA auto-ingest failed")
