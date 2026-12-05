"""Ranking quality metrics for retrieval traces (NDCG@k)."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

RelevanceMap = Mapping[str, Union[int, float]]


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Discounted cumulative gain for a relevance list in rank order."""
    total = 0.0
    for i, rel in enumerate(relevances[: max(0, int(k))]):
        gain = max(0.0, float(rel))
        if gain <= 0:
            continue
        # rank i is position i+1; log2(i+2) == log2(rank+1)
        total += gain / math.log2(i + 2)
    return total


def ndcg_at_k(
    relevance_by_id: RelevanceMap,
    ranked_ids: Sequence[str],
    *,
    k: int = 10,
) -> Optional[float]:
    """NDCG@k for ``ranked_ids`` using graded relevance labels.

    Returns ``None`` when there is no positive relevance mass (undefined NDCG).
    """
    if k <= 0 or not ranked_ids or not relevance_by_id:
        return None

    labels = {
        str(cid): max(0.0, float(rel))
        for cid, rel in relevance_by_id.items()
        if cid is not None and float(rel) > 0
    }
    if not labels:
        return None

    ranked = [str(cid) for cid in ranked_ids if cid]
    gains = [labels.get(cid, 0.0) for cid in ranked[:k]]
    dcg = dcg_at_k(gains, k)

    ideal_ids = sorted(labels.keys(), key=lambda cid: labels[cid], reverse=True)
    idcg = dcg_at_k([labels[cid] for cid in ideal_ids[:k]], k)
    if idcg <= 0:
        return None
    return round(dcg / idcg, 4)


def ndcg_at_k_from_chunks(
    ranked_chunks: Iterable[Dict[str, Any]],
    relevance_by_id: RelevanceMap,
    *,
    k: int = 10,
    id_key: str = "id",
) -> Optional[float]:
    """Convenience wrapper: take chunk dicts already in evaluated rank order."""
    ranked_ids: List[str] = []
    for chunk in ranked_chunks:
        if not isinstance(chunk, dict):
            continue
        cid = chunk.get(id_key)
        if cid is not None:
            ranked_ids.append(str(cid))
    return ndcg_at_k(relevance_by_id, ranked_ids, k=k)
