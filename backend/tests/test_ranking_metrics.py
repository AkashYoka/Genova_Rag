"""Unit tests for NDCG@k ranking metrics."""
from __future__ import annotations

from app.rag.retrieval.ranking_metrics import dcg_at_k, ndcg_at_k


def test_ndcg_perfect_ranking_is_one():
    labels = {"a": 3.0, "b": 2.0, "c": 1.0, "d": 0.0}
    ranked = ["a", "b", "c", "d"]
    assert ndcg_at_k(labels, ranked, k=10) == 1.0


def test_ndcg_worse_than_ideal():
    labels = {"a": 3.0, "b": 2.0, "c": 1.0}
    ranked = ["c", "b", "a"]
    score = ndcg_at_k(labels, ranked, k=10)
    assert score is not None
    assert 0.0 < score < 1.0


def test_ndcg_empty_or_zero_relevance_is_none():
    assert ndcg_at_k({}, ["a"], k=10) is None
    assert ndcg_at_k({"a": 0.0}, ["a"], k=10) is None


def test_dcg_discount_orders_matter():
    assert dcg_at_k([3, 2, 1], 3) > dcg_at_k([1, 2, 3], 3)
