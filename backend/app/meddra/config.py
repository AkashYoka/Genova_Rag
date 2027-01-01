"""MedDRA settings layered on the Genova RAG environment."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from app.config import get_settings as get_genova_settings

BACKEND_ROOT = Path(__file__).resolve().parents[2]
# Local checkout: Genova_RAG/. Docker image copies backend to /app, so the
# parent is /. Prefer a directory that actually contains meddra_files.
_parent = BACKEND_ROOT.parent
ROOT = _parent if (_parent / "meddra_files").exists() or (_parent / "frontend").exists() else BACKEND_ROOT


def _default_data_dir() -> Path:
    # Docker/ECS already persist /app/data. No extra volume or env is required.
    mounted = Path("/app/data")
    if mounted.is_dir():
        return mounted / "meddra"
    return BACKEND_ROOT / "data" / "meddra"


def _usable_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _existing_coding_db(data_dir: Path) -> Path | None:
    candidates = [
        data_dir / "meddra_coding.db",
        Path("/app/data/meddra_coding.db"),
        ROOT / "medical-coding-agent" / "backend" / "data" / "meddra_coding.db",
        ROOT / "medical-coding-agent" / "data" / "meddra_coding.db",
        BACKEND_ROOT / "data" / "meddra" / "meddra_coding.db",
    ]
    for path in candidates:
        if _usable_file(path):
            return path
    return None


def _looks_like_source(path: Path) -> bool:
    if not path.is_dir():
        return False
    return (path / "llt.asc").is_file() or (path / "mdhier.asc").is_file()


def _default_source_path(data_dir: Path) -> Path:
    candidates = [
        data_dir / "source",
        data_dir / "meddra_files",
        Path("/app/data/meddra_files"),
        ROOT / "meddra_files",
        BACKEND_ROOT / "meddra_files",
        Path("/app/meddra_files"),
    ]
    for path in candidates:
        if _looks_like_source(path):
            return path
    return data_dir / "source"


class MeddraSettings:
    """Attribute-compatible stand-in for the old coding-agent Settings object."""

    def __init__(self) -> None:
        genova = get_genova_settings()
        data_dir = Path(os.getenv("MEDDRA_DATA_DIR") or _default_data_dir())
        if not data_dir.is_absolute():
            data_dir = (BACKEND_ROOT / data_dir).resolve()
        self.DATA_DIR = str(data_dir)
        self.ENVIRONMENT = genova.ENVIRONMENT
        self.LOG_FILE = os.getenv("MEDDRA_LOG_FILE") or str(data_dir / "logs" / "meddra.log")

        db_url = (os.getenv("MEDDRA_DATABASE_URL") or "").strip()
        if db_url:
            self.CODING_DATABASE_URL = db_url
        else:
            reused = _existing_coding_db(data_dir)
            self.CODING_DATABASE_URL = f"sqlite:///{reused or (data_dir / 'meddra_coding.db')}"

        source = (os.getenv("MEDDRA_SOURCE_PATH") or "").strip()
        self.MEDDRA_SOURCE_PATH = source or str(_default_source_path(data_dir))

        self.EMBEDDING_PROVIDER = (
            os.getenv("MEDDRA_EMBEDDING_PROVIDER")
            or genova.EMBEDDING_PROVIDER
            or "bedrock"
        )
        self.EMBEDDING_MODEL = os.getenv("MEDDRA_EMBEDDING_MODEL") or genova.EMBEDDING_MODEL
        self.EMBEDDING_DIMENSION = int(
            os.getenv("MEDDRA_EMBEDDING_DIMENSION") or genova.EMBEDDING_DIMENSION or 1024
        )
        self.EMBEDDING_WORKERS = int(os.getenv("MEDDRA_EMBEDDING_WORKERS") or "16")
        self.OLLAMA_BASE_URL = genova.OLLAMA_BASE_URL
        self.BEDROCK_REGION = genova.BEDROCK_REGION
        self.BEDROCK_MODEL_ID = genova.BEDROCK_MODEL_ID
        self.AWS_BEARER_TOKEN_BEDROCK = os.getenv("AWS_BEARER_TOKEN_BEDROCK") or ""
        self.LLM_PROVIDER = os.getenv("MEDDRA_LLM_PROVIDER") or genova.LLM_PROVIDER or "bedrock"
        self.LLM_MODEL = os.getenv("MEDDRA_LLM_MODEL") or genova.LLM_MODEL or genova.BEDROCK_MODEL_ID

        self.MAPPING_LLM_MODEL = os.getenv("MAPPING_LLM_MODEL") or ""
        self.MAPPING_LLM_TIMEOUT_SECONDS = float(os.getenv("MAPPING_LLM_TIMEOUT_SECONDS") or 20)
        self.MAPPING_CONNECT_TIMEOUT_SECONDS = float(os.getenv("MAPPING_CONNECT_TIMEOUT_SECONDS") or 5)
        self.MAPPING_EMBEDDING_TIMEOUT_SECONDS = float(os.getenv("MAPPING_EMBEDDING_TIMEOUT_SECONDS") or 10)
        self.MAPPING_MAX_RETRIES = int(os.getenv("MAPPING_MAX_RETRIES") or 2)
        self.MAPPING_RETRY_DELAY_SECONDS = float(os.getenv("MAPPING_RETRY_DELAY_SECONDS") or 0.5)
        self.MAPPING_JOB_TIMEOUT_SECONDS = float(os.getenv("MAPPING_JOB_TIMEOUT_SECONDS") or 180)
        self.MAPPING_EXCEL_TIMEOUT_SECONDS = float(os.getenv("MAPPING_EXCEL_TIMEOUT_SECONDS") or 900)
        self.MAPPING_MAX_TERMS = int(os.getenv("MAPPING_MAX_TERMS") or 100)
        self.MAPPING_EXCEL_MAX_ROWS = int(os.getenv("MAPPING_EXCEL_MAX_ROWS") or 500)
        self.MAPPING_EXCEL_MAX_BYTES = int(os.getenv("MAPPING_EXCEL_MAX_BYTES") or 5 * 1024 * 1024)
        self.MAPPING_CACHE_TTL_SECONDS = int(os.getenv("MAPPING_CACHE_TTL_SECONDS") or 900)
        self.MAPPING_WORKERS = int(os.getenv("MAPPING_WORKERS") or 2)

        self.CHROMA_PERSIST_DIR = os.getenv("MEDDRA_CHROMA_DIR") or str(data_dir / "chroma_meddra")
        self.KNOWLEDGE_CHROMA_DIR = os.getenv("MEDDRA_KNOWLEDGE_CHROMA_DIR") or str(data_dir / "chroma_knowledge")
        self.RATE_LIMIT_PER_MINUTE = int(os.getenv("MEDDRA_RATE_LIMIT_PER_MINUTE") or 240)
        self.GENOVA_BACKEND_ROOT = str(BACKEND_ROOT)
        self.GENOVA_PYTHON = os.getenv("GENOVA_PYTHON") or ""
        self.GENOVA_INDEX_TIMEOUT_SECONDS = int(os.getenv("GENOVA_INDEX_TIMEOUT_SECONDS") or 1200)
        self.MEDDRA_ENABLED = (os.getenv("MEDDRA_ENABLED") or "true").lower() not in {"0", "false", "no"}
        self.MEDDRA_AUTO_INGEST = (os.getenv("MEDDRA_AUTO_INGEST") or "true").lower() not in {"0", "false", "no"}
        self.CODING_AUTH_DISABLED = False

    @property
    def sqlite_path(self) -> Path | None:
        url = self.CODING_DATABASE_URL
        if url.startswith("sqlite:///"):
            raw = url.replace("sqlite:///", "", 1)
            path = Path(raw)
            if not path.is_absolute():
                path = (BACKEND_ROOT / path).resolve()
            return path
        return None


@lru_cache
def get_settings() -> MeddraSettings:
    return MeddraSettings()
