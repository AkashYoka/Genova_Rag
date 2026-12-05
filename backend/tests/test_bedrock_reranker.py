"""Bedrock Cohere Rerank 3.5 wrapper (no live AWS calls)."""
from __future__ import annotations

from unittest.mock import MagicMock

from app.rag.retrieval import reranker as rr


def test_model_arn_builds_from_id():
    assert (
        rr._model_arn("cohere.rerank-v3-5:0", "us-east-1")
        == "arn:aws:bedrock:us-east-1::foundation-model/cohere.rerank-v3-5:0"
    )
    assert rr._model_arn("arn:aws:bedrock:us-west-2::foundation-model/x", "us-east-1").startswith(
        "arn:"
    )


def test_rerank_orders_by_relevance_score(monkeypatch):
    rr.reset_reranker_for_tests()

    client = MagicMock()
    client.rerank.return_value = {
        "results": [
            {"index": 1, "relevanceScore": 0.9},
            {"index": 0, "relevanceScore": 0.2},
            {"index": 2, "relevanceScore": 0.5},
        ]
    }
    monkeypatch.setattr(rr, "_create_agent_runtime_client", lambda region: client)

    docs = [
        {"id": "a", "text": "low"},
        {"id": "b", "text": "high"},
        {"id": "c", "text": "mid"},
    ]
    out = rr.Reranker(model_name="cohere.rerank-v3-5:0").rerank(
        "q", docs, top_k=2
    )
    assert [d["id"] for d in out] == ["b", "c"]
    assert docs[1]["rerank_score"] == 0.9
    assert docs[0]["rerank_score"] == 0.2
    assert docs[2]["rerank_score"] == 0.5

    call_kwargs = client.rerank.call_args.kwargs
    assert call_kwargs["rerankingConfiguration"]["bedrockRerankingConfiguration"][
        "numberOfResults"
    ] == 3


def test_get_reranker_disabled(monkeypatch):
    rr.reset_reranker_for_tests()
    settings = MagicMock()
    settings.RERANKER_ENABLED = False
    monkeypatch.setattr(rr, "get_settings", lambda: settings)
    assert rr.get_reranker() is None
