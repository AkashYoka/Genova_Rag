"""Embedding providers. Production path is Bedrock Titan V2 over IAM."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Iterable

import httpx
import numpy as np
from botocore.exceptions import BotoCoreError, ClientError

from app.meddra.aws_iam import bedrock_embedding_client, iam_status, load_iam_environment
from app.meddra.config import get_settings
from app.meddra.mapping_runtime import MappingError, TTLCache, control, with_retries

logger = logging.getLogger(__name__)

LOCAL_DIM = 384
TITAN_MODEL_ID = "amazon.titan-embed-text-v2:0"
TITAN_DIM = 1024
TITAN_MAX_CHARS = 16000


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0:
        return vec
    return vec / norm


def local_embed(text: str, dim: int = LOCAL_DIM) -> list[float]:
    vec = np.zeros(dim, dtype=np.float32)
    tokens = [tok for tok in "".join(ch.lower() if ch.isalnum() else " " for ch in text).split() if tok]
    grams = tokens + ["".join(pair) for pair in zip(tokens, tokens[1:])]
    compact = "".join(ch.lower() for ch in text if ch.isalnum())
    grams.extend(compact[i : i + 3] for i in range(max(0, len(compact) - 2)))
    for gram in grams:
        digest = hashlib.blake2b(gram.encode(), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign
    return _normalize(vec).tolist()


def _ollama_available() -> bool:
    settings = get_settings()
    try:
        response = httpx.get(f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=1.5)
        return response.status_code == 200
    except Exception:
        return False


def resolve_provider() -> str:
    settings = get_settings()
    requested = (settings.EMBEDDING_PROVIDER or "bedrock").lower()
    if requested != "auto":
        return requested
    load_iam_environment()
    status = iam_status()
    if status["iam_configured"] or status["credential_source"] == "default_chain":
        return "bedrock"
    if _ollama_available():
        return "ollama"
    return "local"


class Embedder:
    def __init__(self, provider: str | None = None):
        self.provider = provider or resolve_provider()
        settings = get_settings()
        self.workers = max(1, int(settings.EMBEDDING_WORKERS))
        if self.provider == "local":
            self.dim = LOCAL_DIM
        elif self.provider == "bedrock":
            self.dim = TITAN_DIM
            load_iam_environment()
        else:
            self.dim = settings.EMBEDDING_DIMENSION

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.provider == "local":
            return [local_embed(text, self.dim) for text in texts]
        if self.provider == "ollama":
            return [self._ollama_one(text) for text in texts]
        if self.provider == "bedrock":
            if len(texts) == 1 or self.workers == 1:
                return [self._bedrock_one(text) for text in texts]
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                return list(pool.map(self._bedrock_one, texts))
        raise RuntimeError(f"Unknown embedding provider {self.provider}")

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def _ollama_one(self, text: str) -> list[float]:
        settings = get_settings()
        response = httpx.post(
            f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/embeddings",
            json={"model": settings.EMBEDDING_MODEL, "prompt": text},
            timeout=60,
        )
        response.raise_for_status()
        vector = response.json().get("embedding")
        if not vector:
            raise RuntimeError("Ollama returned no embedding")
        return list(vector)

    def _bedrock_one(self, text: str) -> list[float]:
        settings = get_settings()
        raw = (text or " ").strip() or " "
        if len(raw) > TITAN_MAX_CHARS:
            raw = raw[:TITAN_MAX_CHARS]
        client = bedrock_embedding_client()
        model_id = settings.EMBEDDING_MODEL if settings.EMBEDDING_MODEL.startswith("amazon.titan") else TITAN_MODEL_ID
        body = json.dumps({"inputText": raw, "dimensions": TITAN_DIM, "normalize": True})
        last_error: Exception | None = None
        for attempt in range(1, 6):
            try:
                response = client.invoke_model(
                    modelId=model_id,
                    body=body,
                    contentType="application/json",
                    accept="application/json",
                )
                stream = response["body"]
                try:
                    payload = json.loads(stream.read())
                finally:
                    stream.close()
                vector = payload.get("embedding")
                if not vector:
                    raise RuntimeError("Bedrock Titan returned no embedding")
                if len(vector) != TITAN_DIM:
                    raise RuntimeError("Bedrock Titan returned an unexpected embedding dimension")
                return [float(value) for value in vector]
            except (ClientError, BotoCoreError, RuntimeError, TimeoutError, OSError) as exc:
                last_error = exc
                logger.warning("Titan embed attempt %s failed: %s", attempt, exc.__class__.__name__)
                if isinstance(exc, ClientError):
                    code = exc.response.get("Error", {}).get("Code", "")
                    if code in {
                        "AccessDeniedException", "UnrecognizedClientException",
                        "ExpiredTokenException", "ValidationException",
                        "ResourceNotFoundException",
                    }:
                        raise
                if attempt < 5:
                    time.sleep(min(2 ** (attempt - 1), 8))
        raise RuntimeError(f"Bedrock Titan embedding failed: {last_error.__class__.__name__}") from last_error


def vector_to_blob(vector: Iterable[float]) -> bytes:
    return np.asarray(list(vector), dtype=np.float32).tobytes()


def blob_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


_query_cache = TTLCache(maxsize=4096)


def embed_mapping_queries(texts: list[str]) -> dict[str, list[float]]:
    """Deduplicate and embed interactive queries with bounded retries.

    Titan V2 accepts one input per request, so a batch is sent concurrently.
    """
    from app.meddra.llm import interactive_client

    if not texts:
        return {}
    ctl = control()
    settings = get_settings()
    provider = resolve_provider()
    unique = list(dict.fromkeys(texts))
    results: dict[str, list[float]] = {}
    missing: list[str] = []

    def key(text: str):
        return (provider, settings.EMBEDDING_MODEL, settings.EMBEDDING_DIMENSION, text)

    for text in unique:
        cached = _query_cache.get(key(text))
        if cached is not None:
            results[text] = cached
        else:
            missing.append(text)

    def one(text: str) -> list[float]:
        ctl.check()
        if provider == "local":
            return local_embed(text, LOCAL_DIM)
        if provider == "bedrock":
            def invoke():
                model_id = settings.EMBEDDING_MODEL if settings.EMBEDDING_MODEL.startswith("amazon.titan") else TITAN_MODEL_ID
                response = interactive_client("embedding").invoke_model(
                    modelId=model_id,
                    body=json.dumps({"inputText": text, "dimensions": TITAN_DIM, "normalize": True}),
                    contentType="application/json",
                    accept="application/json",
                )
                stream = response["body"]
                try:
                    payload = json.loads(stream.read())
                finally:
                    stream.close()
                vector = payload.get("embedding")
                if not isinstance(vector, list) or len(vector) != TITAN_DIM:
                    raise MappingError("The embedding service returned an invalid vector.", "invalid_response")
                return vector
            return with_retries(invoke, settings.MAPPING_EMBEDDING_TIMEOUT_SECONDS, "Embedding service")
        if provider == "ollama":
            def invoke_ollama():
                response = httpx.post(
                    f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/embeddings",
                    json={"model": settings.EMBEDDING_MODEL, "prompt": text},
                    timeout=httpx.Timeout(
                        settings.MAPPING_EMBEDDING_TIMEOUT_SECONDS,
                        connect=settings.MAPPING_CONNECT_TIMEOUT_SECONDS,
                    ),
                )
                response.raise_for_status()
                vector = response.json().get("embedding")
                if not isinstance(vector, list) or not vector:
                    raise MappingError("The embedding service returned an invalid vector.", "invalid_response")
                return vector
            return with_retries(invoke_ollama, settings.MAPPING_EMBEDDING_TIMEOUT_SECONDS, "Embedding service")
        raise MappingError(f"Unknown embedding provider: {provider}.", "configuration_error")

    def contextual(text: str):
        return one(text)

    if missing:
        workers = min(len(missing), max(1, settings.EMBEDDING_WORKERS), 16)
        if workers == 1:
            for text in missing:
                vector = one(text)
                results[text] = vector
                _query_cache.put(key(text), vector)
        else:
            pool = ThreadPoolExecutor(max_workers=workers)
            futures = {}
            try:
                for text in missing:
                    ctx = copy_context()
                    futures[text] = pool.submit(ctx.run, contextual, text)
                for text, future in futures.items():
                    ctl.check()
                    vector = future.result()
                    results[text] = vector
                    _query_cache.put(key(text), vector)
            finally:
                for future in futures.values():
                    future.cancel()
                # Running calls are bounded by their own deadlines.
                pool.shutdown(wait=False, cancel_futures=True)

    ctl.record("embeddings", provider=provider, requested=len(texts), unique=len(unique),
               cached=len(unique) - len(missing), embedded=len(missing))
    return results
