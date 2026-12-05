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

import logging
from typing import Any, Dict, List, Optional

from app.config import get_settings

logger = logging.getLogger(__name__)

# Cohere Rerank counts query+doc toward ~512 tokens; keep chunk text bounded.
_MAX_DOC_CHARS = 2000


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
    ) -> List[Dict[str, Any]]:
        """Score documents via Bedrock Rerank; return top_k with ``rerank_score``.

        Requests scores for all candidates (for NDCG of stage-1 order), then
        returns the top_k by relevanceScore.
        """
        if not documents:
            return []

        texts: List[str] = []
        for doc in documents:
            raw = doc.get(text_key) if isinstance(doc, dict) else None
            text = str(raw or "").strip()
            if len(text) > _MAX_DOC_CHARS:
                text = text[:_MAX_DOC_CHARS]
            texts.append(text or " ")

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

        # Score every candidate so NDCG@10 can use independent relevance labels.
        number_of_results = max(1, min(len(documents), 1000))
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
        # Attach scores to all returned indices; unscored docs keep 0.
        for doc in documents:
            doc["rerank_score"] = 0.0

        scored_pairs: List[tuple[float, Dict[str, Any]]] = []
        for item in results:
            try:
                idx = int(item.get("index"))
                score = float(item.get("relevanceScore") or 0.0)
            except (TypeError, ValueError):
                continue
            if idx < 0 or idx >= len(documents):
                continue
            documents[idx]["rerank_score"] = score
            scored_pairs.append((score, documents[idx]))

        if not scored_pairs:
            # API returned nothing usable — fall back to original order slice.
            logger.warning("Bedrock rerank returned no scored results; using input order")
            return documents[: max(1, int(top_k))]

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
