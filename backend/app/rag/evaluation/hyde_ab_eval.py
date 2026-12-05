"""
A/B evaluation: baseline retrieval vs HyDE-enabled dense retrieval.

Usage
-----
  # Requires a labeled dataset (≥50 recommended):
  # [
  #   {"question": "...", "document_id": "...", "relevant_chunk_ids": ["doc_12", ...],
  #    "reference_answer": "..." }  # optional for answer accuracy
  # ]

  python -m app.rag.evaluation.hyde_ab_eval \\
      --dataset data/evals/hyde/questions.json \\
      --user-id <uuid> \\
      --out data/evals/hyde/ab_report.json

Does **not** claim HyDE improves quality — it reports measured deltas only.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def _log2(x: float) -> float:
    return math.log(x, 2)


def recall_at_k(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float:
    if not relevant:
        return 0.0
    top = set(ranked[:k])
    return sum(1 for r in relevant if r in top) / len(relevant)


def precision_at_k(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float:
    top = ranked[:k]
    if not top:
        return 0.0
    rel = set(relevant)
    return sum(1 for i in top if i in rel) / len(top)


def mrr(ranked: Sequence[str], relevant: Sequence[str]) -> float:
    rel = set(relevant)
    for i, cid in enumerate(ranked, 1):
        if cid in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: Sequence[str], k: int) -> float:
    rel = set(relevant)
    dcg = 0.0
    for i, cid in enumerate(ranked[:k], 1):
        if cid in rel:
            dcg += 1.0 / _log2(i + 1)
    ideal = min(len(rel), k)
    idcg = sum(1.0 / _log2(i + 1) for i in range(1, ideal + 1))
    return (dcg / idcg) if idcg else 0.0


def _avg(rows: List[Dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return round(sum(float(r[key]) for r in rows) / len(rows), 4)


def _run_retrieve_arm(
    cases: List[Dict[str, Any]],
    *,
    user_id: str,
    hyde: bool,
    top_k: int = 10,
) -> Dict[str, Any]:
    from app.config import get_settings
    from app.rag.retrieval.retriever import retrieve

    settings = get_settings()
    prev = bool(getattr(settings, "HYDE_ENABLED", False))
    settings.HYDE_ENABLED = hyde

    metric_rows: List[Dict[str, Any]] = []
    case_rows: List[Dict[str, Any]] = []
    try:
        for case in cases:
            question = str(case.get("question") or case.get("user_input") or "").strip()
            if not question:
                continue
            doc_id = case.get("document_id")
            relevant = [
                str(x)
                for x in (case.get("relevant_chunk_ids") or case.get("chunk_ids") or [])
                if x
            ]
            t0 = time.perf_counter()
            chunks = retrieve(
                query=question,
                user_id=user_id,
                document_id=str(doc_id) if doc_id else None,
                top_k=top_k,
                infer_filters=False,
            )
            latency_ms = (time.perf_counter() - t0) * 1000
            ranked = [str(c.get("id")) for c in chunks if c.get("id")]
            row = {
                "recall@5": recall_at_k(ranked, relevant, 5),
                "recall@10": recall_at_k(ranked, relevant, 10),
                "precision@5": precision_at_k(ranked, relevant, 5),
                "mrr": mrr(ranked, relevant),
                "ndcg@10": ndcg_at_k(ranked, relevant, 10),
                "latency_ms": round(latency_ms, 2),
                "candidates": len(ranked),
            }
            metric_rows.append(row)
            case_rows.append(
                {
                    "question": question,
                    "document_id": doc_id,
                    "ranked_ids": ranked[:10],
                    "relevant_chunk_ids": relevant,
                    **row,
                }
            )
    finally:
        settings.HYDE_ENABLED = prev

    summary = {
        "hyde_enabled": hyde,
        "n": len(metric_rows),
        "recall@5": _avg(metric_rows, "recall@5"),
        "recall@10": _avg(metric_rows, "recall@10"),
        "precision@5": _avg(metric_rows, "precision@5"),
        "mrr": _avg(metric_rows, "mrr"),
        "ndcg@10": _avg(metric_rows, "ndcg@10"),
        "avg_latency_ms": _avg(metric_rows, "latency_ms"),
        "avg_candidates": _avg(metric_rows, "candidates"),
        "cases": case_rows,
    }
    return summary


def run_ab(
    dataset_path: Path,
    *,
    user_id: str,
    top_k: int = 10,
) -> Dict[str, Any]:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "cases" in raw:
        cases = list(raw["cases"])
    elif isinstance(raw, list):
        cases = raw
    else:
        raise ValueError("Dataset must be a JSON list or {cases: [...]}")

    if len(cases) < 1:
        raise ValueError("Dataset is empty")

    baseline = _run_retrieve_arm(cases, user_id=user_id, hyde=False, top_k=top_k)
    hyde_arm = _run_retrieve_arm(cases, user_id=user_id, hyde=True, top_k=top_k)

    def _delta(key: str) -> float:
        return round(float(hyde_arm[key]) - float(baseline[key]), 4)

    report = {
        "dataset": str(dataset_path),
        "n_cases": len(cases),
        "baseline": {k: baseline[k] for k in (
            "n", "recall@5", "recall@10", "precision@5", "mrr", "ndcg@10",
            "avg_latency_ms", "avg_candidates",
        )},
        "hyde": {k: hyde_arm[k] for k in (
            "n", "recall@5", "recall@10", "precision@5", "mrr", "ndcg@10",
            "avg_latency_ms", "avg_candidates",
        )},
        "delta_hyde_minus_baseline": {
            "recall@5": _delta("recall@5"),
            "recall@10": _delta("recall@10"),
            "precision@5": _delta("precision@5"),
            "mrr": _delta("mrr"),
            "ndcg@10": _delta("ndcg@10"),
            "avg_latency_ms": _delta("avg_latency_ms"),
        },
        "baseline_cases": baseline["cases"],
        "hyde_cases": hyde_arm["cases"],
        "disclaimer": (
            "Measured A/B on the provided labeled set only. "
            "Do not treat positive deltas as guaranteed production gains."
        ),
        "answer_accuracy": (
            "Not computed here — requires reference_answer + LLM/exact judge. "
            "Use pipeline_adapter.run_live_pipeline_case for answer-level scores."
        ),
    }
    return report


def write_template(path: Path, n: int = 50) -> None:
    """Write an empty 50-slot dataset template for labeling against real PDFs."""
    cases = [
        {
            "question": f"TODO question {i+1}",
            "document_id": "",
            "relevant_chunk_ids": [],
            "reference_answer": "",
        }
        for i in range(n)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cases": cases}, indent=2), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HyDE vs baseline retrieval A/B eval")
    parser.add_argument("--dataset", type=Path, help="Labeled JSON dataset path")
    parser.add_argument("--user-id", type=str, help="Owner user_id for Chroma/BM25")
    parser.add_argument("--out", type=Path, default=Path("data/evals/hyde/ab_report.json"))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--write-template",
        type=Path,
        help="Write a 50-question blank template and exit",
    )
    args = parser.parse_args(argv)

    if args.write_template:
        write_template(args.write_template, n=50)
        print(f"Wrote template: {args.write_template}")
        return 0

    if not args.dataset or not args.user_id:
        parser.error("--dataset and --user-id are required unless --write-template")

    report = run_ab(args.dataset, user_id=args.user_id, top_k=args.top_k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "baseline": report["baseline"],
        "hyde": report["hyde"],
        "delta_hyde_minus_baseline": report["delta_hyde_minus_baseline"],
        "wrote": str(args.out),
        "disclaimer": report["disclaimer"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
