"""Deadlines, cancellation, bounded retries, and caches for interactive mapping."""

from __future__ import annotations

import copy
import logging
import queue
import random
import threading
import time
from collections import OrderedDict
from contextvars import ContextVar, copy_context
from typing import Any, Callable

import httpx
from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ProxyConnectionError,
    ReadTimeoutError,
)

from app.meddra.config import get_settings

logger = logging.getLogger(__name__)


class MappingError(Exception):
    def __init__(self, message: str, code: str = "mapping_error", retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class MappingCancelled(MappingError):
    def __init__(self):
        super().__init__("Mapping was cancelled.", "cancelled")


class Control:
    def __init__(self, trace_id: str, timeout: float, debug: bool = False, capture: bool = False):
        self.trace_id = trace_id
        self.deadline = time.monotonic() + timeout
        self.cancelled = threading.Event()
        self.debug = debug
        self.capture = capture or debug
        self.events: list[dict[str, Any]] = []
        self.lock = threading.RLock()
        self.stage = ""

    def check(self) -> None:
        if self.cancelled.is_set():
            raise MappingCancelled()
        if time.monotonic() >= self.deadline:
            raise MappingError("Mapping exceeded its configured time limit. Retry the mapping.", "timeout", True)

    def record(self, event: str, **data: Any) -> None:
        if self.capture:
            if event == "llm_exchange" and not self.debug:
                data = {k: v for k, v in data.items() if k not in {"prompt", "response"}}
            with self.lock:
                self.events.append({"stage": self.stage, "event": event, "time": time.time(), **data})


current_control: ContextVar[Control | None] = ContextVar("mapping_control", default=None)


def control() -> Control:
    value = current_control.get()
    if value is None:
        raise RuntimeError("No mapping context")
    return value


class TTLCache:
    def __init__(self, maxsize: int = 2048):
        self.maxsize = maxsize
        self.data: OrderedDict[Any, tuple[float, Any]] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: Any) -> Any:
        ttl = get_settings().MAPPING_CACHE_TTL_SECONDS
        with self.lock:
            item = self.data.get(key)
            if item is None:
                return None
            if ttl <= 0 or time.monotonic() - item[0] > ttl:
                self.data.pop(key, None)
                return None
            self.data.move_to_end(key)
            return copy.deepcopy(item[1])

    def put(self, key: Any, value: Any) -> None:
        if get_settings().MAPPING_CACHE_TTL_SECONDS <= 0:
            return
        with self.lock:
            self.data[key] = (time.monotonic(), copy.deepcopy(value))
            self.data.move_to_end(key)
            while len(self.data) > self.maxsize:
                self.data.popitem(last=False)

    def clear(self) -> None:
        with self.lock:
            self.data.clear()


TRANSIENT_CODES = {
    "ThrottlingException", "Throttling", "TooManyRequestsException",
    "ServiceUnavailableException", "ServiceUnavailable", "InternalServerException",
    "InternalFailure", "ModelNotReadyException", "ModelTimeoutException",
    "RequestTimeout", "RequestTimeoutException", "500", "502", "503", "504",
}

# Bound the number of provider calls left running after cancellation or timeout.
_slots = threading.BoundedSemaphore(64)


def classify(exc: Exception, service: str) -> MappingError:
    if isinstance(exc, MappingError):
        return exc
    if isinstance(exc, (TimeoutError, httpx.TimeoutException, ConnectTimeoutError, ReadTimeoutError)):
        return MappingError(f"{service} timed out.", "timeout", True)
    if isinstance(exc, ClientError):
        code = str(exc.response.get("Error", {}).get("Code", "Unknown"))
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        retryable = code in TRANSIENT_CODES or status in {429, 500, 502, 503, 504}
        return MappingError(f"{service} failed ({code}).", "provider_error", retryable)
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return MappingError(
            f"{service} failed (HTTP {status}).", "provider_error",
            status in {408, 429, 500, 502, 503, 504},
        )
    if isinstance(exc, (
        ConnectionError, ConnectionClosedError, EndpointConnectionError,
        ProxyConnectionError, httpx.TransportError,
    )):
        return MappingError(f"Could not connect to {service}.", "connection_error", True)
    return MappingError(f"{service} failed ({exc.__class__.__name__}).", "provider_error", False)


def _call_with_deadline(fn: Callable[[], Any], timeout: float, service: str) -> Any:
    ctl = control()
    ctl.check()
    if not _slots.acquire(blocking=False):
        raise MappingError("The model service is busy. Retry shortly.", "busy", True)
    result: queue.Queue = queue.Queue(maxsize=1)
    ctx = copy_context()

    def run() -> None:
        try:
            result.put((True, ctx.run(fn)))
        except BaseException as exc:
            result.put((False, exc))
        finally:
            _slots.release()

    thread = threading.Thread(target=run, daemon=True, name="mapping-provider")
    try:
        thread.start()
    except BaseException:
        _slots.release()
        raise
    end = min(time.monotonic() + timeout, ctl.deadline)
    while True:
        ctl.check()
        remaining = end - time.monotonic()
        if remaining <= 0:
            raise MappingError(f"{service} timed out after {timeout:g} seconds.", "timeout", True)
        try:
            ok, value = result.get(timeout=min(0.1, remaining))
        except queue.Empty:
            continue
        ctl.check()
        if ok:
            return value
        if isinstance(value, Exception):
            raise classify(value, service) from value
        raise MappingError(f"{service} stopped unexpectedly.")


def with_retries(fn: Callable[[], Any], timeout: float, service: str) -> Any:
    ctl = control()
    settings = get_settings()
    attempts = settings.MAPPING_MAX_RETRIES + 1
    for attempt in range(1, attempts + 1):
        ctl.check()
        started = time.monotonic()
        try:
            value = _call_with_deadline(fn, timeout, service)
        except MappingCancelled:
            raise
        except MappingError as exc:
            elapsed = round((time.monotonic() - started) * 1000)
            ctl.record("provider_error", service=service, attempt=attempt, error=str(exc),
                       retryable=exc.retryable, duration_ms=elapsed)
            logger.warning(
                "mapping provider error trace=%s service=%s attempt=%s code=%s duration_ms=%s",
                ctl.trace_id, service, attempt, exc.code, elapsed,
            )
            if not exc.retryable or attempt >= attempts:
                raise MappingError(
                    f"{exc} ({attempt} attempt{'s' if attempt != 1 else ''})",
                    exc.code, exc.retryable,
                ) from exc
            delay = settings.MAPPING_RETRY_DELAY_SECONDS * (2 ** (attempt - 1))
            delay += random.uniform(0, delay * 0.2) if delay else 0
            if time.monotonic() + delay >= ctl.deadline:
                raise
            ctl.cancelled.wait(delay)
            ctl.check()
        else:
            ctl.record("provider_call", service=service, attempt=attempt,
                       duration_ms=round((time.monotonic() - started) * 1000))
            return value
    raise MappingError(f"{service} failed.")
