"""
Bedrock Cohere Rerank 3.5 (``cohere.rerank-v3-5:0``).

Verified config (config.py):
  RERANKER_ENABLED = True
  RERANKER_MODEL   = "cohere.rerank-v3-5:0"
  TOP_K_RERANK     = 8
  BEDROCK_REGION   = "us-east-1"  (Cohere Rerank is available here)

When disabled, ``retriever.retrieve`` sorts by RRF ``score`` and slices
``[:TOP_K_RERANK]`` — this file is not invoked.

Uses the Bedrock Agent Runtime ``rerank`` API (not InvokeModel).
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from app.config import get_settings

logger = logging.getLogger(__name__)

# Cohere Rerank counts query+doc toward ~512 tokens; keep chunk text bounded.
_MAX_DOC_CHARS = 2000

_LAST_RERANK_META: Dict[str, Any] = {}
_RESULT_CACHE: "OrderedDict[str, Tuple[float, Dict[str, float]]]" = OrderedDict()
_RESULT_CACHE_LOCK = threading.RLock()
_RESULT_CACHE_STATS = {"hits": 0, "misses": 0}


def get_last_rerank_meta() -> Dict[str, Any]:
    """Telemetry from the most recent ``Reranker.rerank`` call in this process."""
    return dict(_LAST_RERANK_META)


def rerank_cache_stats() -> Dict[str, Any]:
    with _RESULT_CACHE_LOCK:
        return {
            "size": len(_RESULT_CACHE),
            "hits": int(_RESULT_CACHE_STATS["hits"]),
            "misses": int(_RESULT_CACHE_STATS["misses"]),
        }


def clear_rerank_cache() -> None:
    with _RESULT_CACHE_LOCK:
        _RESULT_CACHE.clear()
        _RESULT_CACHE_STATS["hits"] = 0
        _RESULT_CACHE_STATS["misses"] = 0


def _region() -> str:
    settings = get_settings()
    return (getattr(settings, "BEDROCK_REGION", None) or "us-east-1").strip() or "us-east-1"


def _model_id(model_name: Optional[str] = None) -> str:
    settings = get_settings()
    raw = (model_name or getattr(settings, "RERANKER_MODEL", "") or "").strip()
    return raw or "cohere.rerank-v3-5:0"


def _model_arn(model_id: str, region: str) -> str:
    if model_id.startswith("arn:"):
        return model_id
    return f"arn:aws:bedrock:{region}::foundation-model/{model_id}"


def _create_agent_runtime_client(region: str) -> Any:
    try:
        import boto3
    except ImportError as exc:
        raise RuntimeError(
            "boto3 is required for Bedrock rerank. Install with: pip install boto3"
        ) from exc
    # Same auth path as Nova: bearer token when set, else IAM/task role.
    try:
        from app.rag.llm.bedrock_client import _optional_bearer_token

        _optional_bearer_token()
    except Exception:
        pass
    return boto3.client("bedrock-agent-runtime", region_name=region)


def _doc_fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _cache_key(
    *,
    user_id: str,
    query: str,
    model_id: str,
    doc_ids: List[str],
    fingerprints: List[str],
) -> str:
    raw = "|".join(
        [
            user_id or "-",
            model_id,
            query.strip().lower(),
            ",".join(doc_ids),
            ",".join(fingerprints),
        ]
    )
    return "rerank:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _estimate_rerank_cost(model_id: str, *, cache_hit: bool) -> Dict[str, Any]:
    if cache_hit:
        return {
            "estimated_cost_usd": 0.0,
            "cost_type": "cache_hit",
            "pricing_note": "Rerank result served from cache — $0 API cost.",
            "api_calls": 0,
        }
    try:
        from app.pricing import estimate_cost_usd

        est = estimate_cost_usd(
            provider="bedrock",
            model_id=model_id,
            input_tokens=1,
        )
        est["api_calls"] = 1
        return est
    except Exception:
        return {
            "estimated_cost_usd": None,
            "cost_type": "unavailable",
            "api_calls": 1,
        }


def _dedupe_documents(
    documents: List[Dict[str, Any]],
    text_key: str,
) -> Tuple[List[Dict[str, Any]], List[int]]:
    """Drop duplicate chunk ids / identical truncated texts before Bedrock.

    Returns (unique_docs, index_map) where index_map[i] = original index of
    unique_docs[i].
    """
    seen_ids: set[str] = set()
    seen_fp: set[str] = set()
    unique: List[Dict[str, Any]] = []
    index_map: List[int] = []
    for idx, doc in enumerate(documents):
        cid = str(doc.get("id") or "").strip()
        raw = doc.get(text_key) if isinstance(doc, dict) else None
        text = str(raw or "").strip()
        if len(text) > _MAX_DOC_CHARS:
            text = text[:_MAX_DOC_CHARS]
        fp = _doc_fingerprint(text or " ")
        if cid and cid in seen_ids:
            continue
        if fp in seen_fp:
            continue
        if cid:
            seen_ids.add(cid)
        seen_fp.add(fp)
        unique.append(doc)
        index_map.append(idx)
    return unique, index_map


class Reranker:
    """Bedrock Cohere Rerank wrapper used when ``RERANKER_ENABLED`` is true."""

    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        # ``device`` kept for call-site compatibility; unused for Bedrock.
        _ = device
        self.model_name = _model_id(model_name)
        self.region = _region()
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            logger.info(
                "Initializing Bedrock reranker %s in %s",
                self.model_name,
                self.region,
            )
            self._client = _create_agent_runtime_client(self.region)
        return self._client

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5,
        text_key: str = "text",
        user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Score documents via Bedrock Rerank; return top_k with ``rerank_score``.

        Requests scores for all unique candidates (for NDCG of stage-1 order),
        then returns the top_k by relevanceScore. Optional process/Redis-backed
        score cache is keyed by user + query + chunk fingerprints.
        """
        global _LAST_RERANK_META
        t0 = time.perf_counter()
        if not documents:
            _LAST_RERANK_META = {
                "candidates_in": 0,
                "unique_candidates": 0,
                "cache_hit": False,
                "latency_ms": 0.0,
                "api_calls": 0,
            }
            return []

        unique_docs, _index_map = _dedupe_documents(documents, text_key)
        settings = get_settings()
        cache_enabled = bool(
            getattr(settings, "RERANK_RESULT_CACHE_ENABLED", True)
        )
        cache_ttl = int(getattr(settings, "RERANK_RESULT_CACHE_TTL", 1800) or 1800)

        texts: List[str] = []
        doc_ids: List[str] = []
        fingerprints: List[str] = []
        for doc in unique_docs:
            raw = doc.get(text_key) if isinstance(doc, dict) else None
            text = str(raw or "").strip()
            if len(text) > _MAX_DOC_CHARS:
                text = text[:_MAX_DOC_CHARS]
            text = text or " "
            texts.append(text)
            doc_ids.append(str(doc.get("id") or f"anon:{len(doc_ids)}"))
            fingerprints.append(_doc_fingerprint(text))

        cache_key = _cache_key(
            user_id=str(user_id or "-"),
            query=query,
            model_id=self.model_name,
            doc_ids=doc_ids,
            fingerprints=fingerprints,
        )
        score_by_id: Optional[Dict[str, float]] = None
        cache_hit = False

        if cache_enabled:
            # Process LRU first, then Redis if available.
            now = time.time()
            with _RESULT_CACHE_LOCK:
                cached = _RESULT_CACHE.get(cache_key)
                if cached is not None:
                    expires_at, payload = cached
                    if expires_at >= now:
                        _RESULT_CACHE.move_to_end(cache_key)
                        _RESULT_CACHE_STATS["hits"] += 1
                        score_by_id = dict(payload)
                        cache_hit = True
                    else:
                        _RESULT_CACHE.pop(cache_key, None)
            if score_by_id is None:
                try:
                    from app.cache import _get_redis

                    r = _get_redis()
                    if r is not None:
                        raw = r.get(cache_key)
                        if raw:
                            parsed = json.loads(raw)
                            if isinstance(parsed, dict):
                                score_by_id = {
                                    str(k): float(v) for k, v in parsed.items()
                                }
                                cache_hit = True
                                with _RESULT_CACHE_LOCK:
                                    _RESULT_CACHE_STATS["hits"] += 1
                except Exception as exc:
                    logger.debug("Rerank Redis cache read skipped: %s", exc)

        if score_by_id is None:
            with _RESULT_CACHE_LOCK:
                _RESULT_CACHE_STATS["misses"] += 1
            sources = [
                {
                    "type": "INLINE",
                    "inlineDocumentSource": {
                        "type": "TEXT",
                        "textDocument": {"text": text},
                    },
                }
                for text in texts
            ]

            # Score every unique candidate so NDCG@10 can use independent labels.
            number_of_results = max(1, min(len(unique_docs), 1000))
            client = self._get_client()
            model_arn = _model_arn(self.model_name, self.region)

            try:
                response = client.rerank(
                    queries=[{"type": "TEXT", "textQuery": {"text": query}}],
                    sources=sources,
                    rerankingConfiguration={
                        "type": "BEDROCK_RERANKING_MODEL",
                        "bedrockRerankingConfiguration": {
                            "numberOfResults": number_of_results,
                            "modelConfiguration": {"modelArn": model_arn},
                        },
                    },
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Bedrock Cohere rerank failed ({self.model_name}): {exc}"
                ) from exc

            results = list(response.get("results") or [])
            score_by_id = {}
            for item in results:
                try:
                    idx = int(item.get("index"))
                    score = float(item.get("relevanceScore") or 0.0)
                except (TypeError, ValueError):
                    continue
                if idx < 0 or idx >= len(unique_docs):
                    continue
                score_by_id[doc_ids[idx]] = score

            if cache_enabled and score_by_id:
                expires_at = time.time() + max(60, cache_ttl)
                with _RESULT_CACHE_LOCK:
                    _RESULT_CACHE[cache_key] = (expires_at, dict(score_by_id))
                    _RESULT_CACHE.move_to_end(cache_key)
                    while len(_RESULT_CACHE) > 256:
                        _RESULT_CACHE.popitem(last=False)
                try:
                    from app.cache import CACHE_TTL, _ensure_config, _get_redis

                    _ensure_config()
                    r = _get_redis()
                    if r is not None:
                        r.setex(
                            cache_key,
                            max(60, cache_ttl or CACHE_TTL),
                            json.dumps(score_by_id),
                        )
                except Exception as exc:
                    logger.debug("Rerank Redis cache write skipped: %s", exc)

        # Apply scores onto the original document list (deduped set first).
        id_to_score = score_by_id or {}
        for doc in documents:
            doc["rerank_score"] = 0.0
        scored_pairs: List[tuple[float, Dict[str, Any]]] = []
        for doc, doc_id in zip(unique_docs, doc_ids):
            score = float(id_to_score.get(doc_id, 0.0))
            doc["rerank_score"] = score
            scored_pairs.append((score, doc))

        cost = _estimate_rerank_cost(self.model_name, cache_hit=cache_hit)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _LAST_RERANK_META = {
            "candidates_in": len(documents),
            "unique_candidates": len(unique_docs),
            "deduped": len(documents) - len(unique_docs),
            "cache_hit": cache_hit,
            "latency_ms": latency_ms,
            "model": self.model_name,
            "api_calls": int(cost.get("api_calls") or 0),
            "estimated_cost_usd": cost.get("estimated_cost_usd"),
            "cost_type": cost.get("cost_type"),
            "pricing_note": cost.get("pricing_note"),
        }

        if not scored_pairs:
            logger.warning("Bedrock rerank returned no scored results; using input order")
            return unique_docs[: max(1, int(top_k))]

        scored_pairs.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored_pairs[: max(1, int(top_k))]]


_reranker_instance: Optional[Reranker] = None


def get_reranker(model_name: Optional[str] = None) -> Optional[Reranker]:
    """Return singleton Bedrock Reranker, or None when ``RERANKER_ENABLED`` is false."""
    global _reranker_instance
    settings = get_settings()
    if not getattr(settings, "RERANKER_ENABLED", False):
        return None
    if _reranker_instance is None:
        _reranker_instance = Reranker(model_name=model_name)
    elif model_name and _reranker_instance.model_name != _model_id(model_name):
        _reranker_instance = Reranker(model_name=model_name)
    return _reranker_instance


def reset_reranker_for_tests() -> None:
    """Clear the process singleton (unit tests)."""
    global _reranker_instance
    _reranker_instance = None
    clear_rerank_cache()
