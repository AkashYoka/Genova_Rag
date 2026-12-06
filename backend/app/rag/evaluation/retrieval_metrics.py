"""Offline retrieval ranking metrics for whole-corpus evaluation.

Metrics (binary relevance unless graded map provided):
  - Recall@K / Precision@K
  - MRR (Mean Reciprocal Rank)
  - NDCG@K (delegates to ranking_metrics.ndcg_at_k)
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Union

from app.rag.retrieval.ranking_metrics import ndcg_at_k

RelevanceIds = Iterable[str]
RelevanceMap = Mapping[str, Union[int, float]]


def _as_id_set(ids: Optional[RelevanceIds]) -> Set[str]:
    if not ids:
        return set()
    return {str(x) for x in ids if x is not None and str(x)}


def recall_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: RelevanceIds,
    *,
    k: int,
) -> Optional[float]:
    """Fraction of relevant ids found in the top-k ranked results."""
    gold = _as_id_set(relevant_ids)
    if not gold or k <= 0:
        return None
    hit = sum(1 for cid in ranked_ids[:k] if str(cid) in gold)
    return round(hit / len(gold), 4)


def precision_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: RelevanceIds,
    *,
    k: int,
) -> Optional[float]:
    """Fraction of the top-k ranked results that are relevant."""
    gold = _as_id_set(relevant_ids)
    if k <= 0:
        return None
    top = [str(cid) for cid in ranked_ids[:k]]
    if not top:
        return 0.0
    hit = sum(1 for cid in top if cid in gold)
    return round(hit / len(top), 4)


def mrr(
    ranked_ids: Sequence[str],
    relevant_ids: RelevanceIds,
) -> Optional[float]:
    """Mean Reciprocal Rank for a single query (1/rank of first relevant)."""
    gold = _as_id_set(relevant_ids)
    if not gold:
        return None
    for i, cid in enumerate(ranked_ids, start=1):
        if str(cid) in gold:
            return round(1.0 / i, 4)
    return 0.0


def binary_relevance_map(relevant_ids: RelevanceIds) -> Dict[str, float]:
    return {str(cid): 1.0 for cid in _as_id_set(relevant_ids)}


def evaluate_ranked_list(
    ranked_ids: Sequence[str],
    relevant_ids: RelevanceIds,
    *,
    ks: Sequence[int] = (5, 10, 20),
    relevance_by_id: Optional[RelevanceMap] = None,
) -> Dict[str, Optional[float]]:
    """Compute Recall/Precision@K, MRR, and NDCG@10 for one ranked list."""
    out: Dict[str, Optional[float]] = {
        "mrr": mrr(ranked_ids, relevant_ids),
    }
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(ranked_ids, relevant_ids, k=k)
        out[f"precision@{k}"] = precision_at_k(ranked_ids, relevant_ids, k=k)
    labels = relevance_by_id or binary_relevance_map(relevant_ids)
    out["ndcg@10"] = ndcg_at_k(labels, [str(x) for x in ranked_ids], k=10)
    return out


def summarize_metric_rows(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Optional[float]]:
    """Mean of numeric metric columns across query rows (null if empty)."""
    buckets: Dict[str, List[float]] = {}
    for row in rows:
        for key, value in row.items():
            if isinstance(value, (int, float)) and value == value:
                buckets.setdefault(str(key), []).append(float(value))
    return {
        key: (round(sum(vals) / len(vals), 4) if vals else None)
        for key, vals in buckets.items()
    }
