"""Request-id context for MedDRA mapping jobs. Uses Genova logging."""

from __future__ import annotations

import uuid
from contextvars import ContextVar

request_id_var: ContextVar[str] = ContextVar("meddra_request_id", default="-")


def new_request_id() -> str:
    value = uuid.uuid4().hex[:16]
    request_id_var.set(value)
    return value


def setup_logging() -> None:
    return
