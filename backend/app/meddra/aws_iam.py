"""IAM credential bootstrap for Bedrock.

Uses the standard AWS chain: environment variables, shared credentials/profile,
then instance/task role. In local development, missing AWS keys may be read from
the existing RAG backend `.env` so the coding agent can reuse the same IAM user
without copying secrets into this application.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from botocore.config import Config

from app.meddra.config import ROOT, get_settings

logger = logging.getLogger(__name__)

_AWS_KEYS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_BEARER_TOKEN_BEDROCK",
)

_BOTO_CONFIG = Config(
    retries={"max_attempts": 10, "mode": "adaptive"},
    read_timeout=120,
    connect_timeout=15,
    max_pool_connections=64,
)


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def load_iam_environment() -> None:
    """Populate process env from local files when IAM keys are not already set."""
    settings = get_settings()
    if settings.AWS_BEARER_TOKEN_BEDROCK and not os.getenv("AWS_BEARER_TOKEN_BEDROCK"):
        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = settings.AWS_BEARER_TOKEN_BEDROCK

    already = bool(os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("AWS_PROFILE") or os.getenv("AWS_BEARER_TOKEN_BEDROCK"))
    if already:
        if not os.getenv("AWS_DEFAULT_REGION") and not os.getenv("AWS_REGION"):
            os.environ["AWS_DEFAULT_REGION"] = settings.BEDROCK_REGION
        return

    candidates = [
        ROOT / "backend" / ".env",
        ROOT / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    loaded_from = None
    for path in candidates:
        parsed = _parse_env_file(path)
        if parsed.get("AWS_ACCESS_KEY_ID") or parsed.get("AWS_PROFILE") or parsed.get("AWS_BEARER_TOKEN_BEDROCK"):
            for key in _AWS_KEYS:
                if parsed.get(key) and not os.getenv(key):
                    os.environ[key] = parsed[key]
            loaded_from = str(path)
            break

    if not os.getenv("AWS_DEFAULT_REGION") and not os.getenv("AWS_REGION"):
        os.environ["AWS_DEFAULT_REGION"] = settings.BEDROCK_REGION
        os.environ["AWS_REGION"] = settings.BEDROCK_REGION

    if loaded_from:
        logger.info("Loaded AWS IAM environment from existing local credential file")


@lru_cache
def bedrock_runtime_client():
    import boto3

    load_iam_environment()
    settings = get_settings()
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or settings.BEDROCK_REGION
    return boto3.client("bedrock-runtime", region_name=region, config=_BOTO_CONFIG)


@lru_cache
def bedrock_embedding_client():
    import boto3

    load_iam_environment()
    settings = get_settings()
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or settings.BEDROCK_REGION
    config = _BOTO_CONFIG.merge(
        Config(
            read_timeout=20,
            connect_timeout=10,
            retries={"mode": "standard", "total_max_attempts": 3},
            tcp_keepalive=True,
        )
    )
    return boto3.client("bedrock-runtime", region_name=region, config=config)


@lru_cache
def bedrock_interactive_client(kind: str = "llm"):
    """Interactive client; the mapping pipeline owns retries and deadlines."""
    import boto3

    load_iam_environment()
    settings = get_settings()
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or settings.BEDROCK_REGION
    timeout = (
        settings.MAPPING_EMBEDDING_TIMEOUT_SECONDS if kind == "embedding"
        else settings.MAPPING_LLM_TIMEOUT_SECONDS
    )
    config = Config(
        read_timeout=timeout,
        connect_timeout=settings.MAPPING_CONNECT_TIMEOUT_SECONDS,
        retries={"mode": "standard", "total_max_attempts": 1},
        max_pool_connections=64,
        tcp_keepalive=True,
    )
    return boto3.client("bedrock-runtime", region_name=region, config=config)


def iam_status() -> dict[str, str | bool]:
    """Return non-secret IAM readiness for health checks."""
    load_iam_environment()
    source = "none"
    if os.getenv("AWS_BEARER_TOKEN_BEDROCK"):
        source = "bearer"
    elif os.getenv("AWS_ACCESS_KEY_ID"):
        source = "iam_keys"
    elif os.getenv("AWS_PROFILE"):
        source = "profile"
    else:
        source = "default_chain"
    return {
        "iam_configured": source != "none",
        "credential_source": source,
        "region": os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or get_settings().BEDROCK_REGION,
    }
