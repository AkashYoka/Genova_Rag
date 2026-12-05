"""
Synthetic before/after evaluation for metadata filtering.

This does **not** claim production quality gains. It measures filter correctness
and candidate-pool shrinkage on a fixed in-memory corpus so CI can track
regressions in filter push-down / BM25 eligibility.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from app.rag.retrieval.metadata_filters import (
    MetadataFilter,
    chunk_matches,
    resolve_filters,
)


@dataclass
class EvalCase:
    question: str
    relevant_ids: Sequence[str]
    expected: Optional[MetadataFilter] = None
    infer: bool = True


CORPUS: List[Dict[str, Any]] = [
    {
        "id": "docA_0",
        "document_id": "docA",
        "page": 1,
        "chunk_type": "text",
        "section": "Introduction",
        "text": "Overview of the product.",
    },
    {
        "id": "docA_1",
        "document_id": "docA",
        "page": 5,
        "chunk_type": "text",
        "section": "Adverse Reactions",
        "text": "Common adverse reactions include headache.",
    },
    {
        "id": "docA_2",
        "document_id": "docA",
        "page": 9,
        "chunk_type": "table",
        "table_id": "t_dose",
        "section": "Dosage",
        "text": "Table 1. Dosage schedule 150 mg 300 mg",
    },
    {
        "id": "docB_0",
        "document_id": "docB",
        "page": 5,
        "chunk_type": "text",
        "section": "Other",
        "text": "Unrelated page five content.",
    },
    {
        "id": "docB_1",
        "document_id": "docB",
        "page": 2,
        "chunk_type": "table",
        "table_id": "t_other",
        "section": "Labs",
        "text": "Table 2. Lab values",
    },
]


CASES: List[EvalCase] = [
    EvalCase(
        "What is mentioned on page 5?",
        relevant_ids=["docA_1", "docB_0"],
        infer=True,
    ),
    EvalCase(
        "Show me the tables containing dosage information.",
        relevant_ids=["docA_2"],
        infer=True,
    ),
    EvalCase(
        "Find information in the Adverse Reactions section.",
        relevant_ids=["docA_1"],
        infer=True,
    ),
    EvalCase(
        "General product overview question with no metadata cue.",
        relevant_ids=["docA_0"],
        expected=MetadataFilter(),
        infer=True,
    ),
    EvalCase(
        "Anything in doc A",
        relevant_ids=["docA_0", "docA_1", "docA_2"],
        expected=MetadataFilter(document_ids=["docA"]),
        infer=False,
    ),
]


def _recall_at_k(ranked_ids: Sequence[str], relevant: Sequence[str], k: int) -> float:
    if not relevant:
        return 0.0
    hit = sum(1 for i in ranked_ids[:k] if i in set(relevant))
    return hit / len(relevant)


def _precision_at_k(ranked_ids: Sequence[str], relevant: Sequence[str], k: int) -> float:
    top = ranked_ids[:k]
    if not top:
        return 0.0
    return sum(1 for i in top if i in set(relevant)) / len(top)


def _mrr(ranked_ids: Sequence[str], relevant: Sequence[str]) -> float:
    rel = set(relevant)
    for i, cid in enumerate(ranked_ids, 1):
        if cid in rel:
            return 1.0 / i
    return 0.0


def _ndcg_at_k(ranked_ids: Sequence[str], relevant: Sequence[str], k: int) -> float:
    rel = set(relevant)
    dcg = 0.0
    for i, cid in enumerate(ranked_ids[:k], 1):
        if cid in rel:
            dcg += 1.0 / _log2(i + 1)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / _log2(i + 1) for i in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg else 0.0


def _log2(x: float) -> float:
    import math

    return math.log(x, 2)


def run_synthetic_eval() -> Dict[str, Any]:
    """Run before (no filter) vs after (resolved filter) on the synthetic corpus."""
    before_metrics = []
    after_metrics = []
    rows = []

    for case in CASES:
        t0 = time.perf_counter()
        # Before: full corpus order as a naive baseline (document order).
        before_ids = [c["id"] for c in CORPUS]
        before_pool = len(before_ids)

        resolved = (
            case.expected
            if case.expected is not None and not case.infer
            else resolve_filters(
                query=case.question,
                explicit=case.expected,
                infer=case.infer,
            )
        )
        # Explicit document-only case
        if case.expected and case.expected.document_ids and not case.infer:
            resolved = case.expected

        after_chunks = [c for c in CORPUS if chunk_matches(c, resolved)]
        after_ids = [c["id"] for c in after_chunks]
        latency_ms = (time.perf_counter() - t0) * 1000

        b = {
            "recall@5": _recall_at_k(before_ids, case.relevant_ids, 5),
            "recall@10": _recall_at_k(before_ids, case.relevant_ids, 10),
            "precision@5": _precision_at_k(before_ids, case.relevant_ids, 5),
            "mrr": _mrr(before_ids, case.relevant_ids),
            "ndcg@10": _ndcg_at_k(before_ids, case.relevant_ids, 10),
            "candidates": before_pool,
        }
        a = {
            "recall@5": _recall_at_k(after_ids, case.relevant_ids, 5),
            "recall@10": _recall_at_k(after_ids, case.relevant_ids, 10),
            "precision@5": _precision_at_k(after_ids, case.relevant_ids, 5),
            "mrr": _mrr(after_ids, case.relevant_ids),
            "ndcg@10": _ndcg_at_k(after_ids, case.relevant_ids, 10),
            "candidates": len(after_ids),
            "latency_ms": round(latency_ms, 3),
        }
        before_metrics.append(b)
        after_metrics.append(a)
        rows.append(
            {
                "question": case.question,
                "filter_notes": getattr(resolved, "notes", []),
                "before": b,
                "after": a,
            }
        )

    def _avg(items: List[Dict[str, Any]], key: str) -> float:
        return round(sum(float(i[key]) for i in items) / max(len(items), 1), 4)

    summary = {
        "before": {k: _avg(before_metrics, k) for k in ("recall@5", "recall@10", "precision@5", "mrr", "ndcg@10")},
        "after": {k: _avg(after_metrics, k) for k in ("recall@5", "recall@10", "precision@5", "mrr", "ndcg@10")},
        "avg_candidates_before": _avg(before_metrics, "candidates"),
        "avg_candidates_after": _avg(after_metrics, "candidates"),
        "cases": rows,
        "disclaimer": (
            "Synthetic corpus only — not a claim of production answer-quality improvement."
        ),
    }
    return summary


if __name__ == "__main__":
    import json

    print(json.dumps(run_synthetic_eval(), indent=2))
