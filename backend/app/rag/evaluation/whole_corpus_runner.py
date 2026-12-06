"""Live whole-corpus retrieval evaluation harness.

Usage (from backend/, with app deps + indexed corpus)::

    python -m app.rag.evaluation.whole_corpus_runner \\
        --dataset data/evals/ragas/datasets/whole_corpus.json \\
        --out data/evals/ragas/reports/whole_corpus_retrieval.json

Does not fabricate scores. Cases without relevant_* ids contribute latency only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from app.rag.evaluation.retrieval_metrics import (
    evaluate_ranked_list,
    summarize_metric_rows,
)


def _chunk_ids(chunks: Sequence[Dict[str, Any]]) -> List[str]:
    return [str(c.get("id")) for c in chunks if c.get("id") is not None]


def _doc_ids(chunks: Sequence[Dict[str, Any]]) -> List[str]:
    out: List[str] = []
    seen = set()
    for chunk in chunks:
        doc = chunk.get("document_id")
        if doc is None:
            continue
        text = str(doc)
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out


def evaluate_case(
    case: Dict[str, Any],
    *,
    user_id: str,
) -> Dict[str, Any]:
    """Run unscoped retrieve for one case and score ranking metrics."""
    from app.rag.retrieval.retriever import retrieve

    question = str(case.get("user_input") or "").strip()
    relevant_chunks = list(case.get("relevant_chunk_ids") or [])
    relevant_docs = list(case.get("relevant_document_ids") or [])

    t0 = time.perf_counter()
    chunks = retrieve(
        query=question,
        user_id=user_id,
        document_id=None,
        document_ids=None,
        top_k=None,
        infer_filters=False,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    ranked_chunk_ids = _chunk_ids(chunks)
    ranked_doc_ids = _doc_ids(chunks)
    metrics: Dict[str, Optional[float]] = {}
    if relevant_chunks:
        metrics = evaluate_ranked_list(ranked_chunk_ids, relevant_chunks)
    elif relevant_docs:
        # Document-level proxy when chunk gold is unavailable.
        metrics = evaluate_ranked_list(ranked_doc_ids, relevant_docs)

    rerank_latency = None
    for chunk in chunks:
        # Stashed on traces; chunks themselves may carry rerank_score only.
        break
    return {
        "id": case.get("id"),
        "user_input": question,
        "success": True,
        "latency_ms": latency_ms,
        "rerank_latency_ms": rerank_latency,
        "retrieved_chunk_ids": ranked_chunk_ids,
        "retrieved_document_ids": ranked_doc_ids,
        "metrics": metrics,
        "tags": list(case.get("tags") or []),
    }


def run_dataset(path: Path, *, user_id: Optional[str] = None) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = list(payload.get("cases") or [])
    uid = user_id or str(payload.get("user_id") or "").strip()
    if not uid or uid.startswith("REPLACE_"):
        raise SystemExit("Set a real user_id in the dataset or pass --user-id")

    rows: List[Dict[str, Any]] = []
    for case in cases:
        if str(case.get("user_input") or "").startswith("REPLACE_") or "[PRODUCT]" in str(
            case.get("user_input") or ""
        ):
            rows.append(
                {
                    "id": case.get("id"),
                    "success": False,
                    "error": "placeholder_case_skipped",
                }
            )
            continue
        try:
            rows.append(evaluate_case(case, user_id=uid))
        except Exception as exc:
            rows.append(
                {
                    "id": case.get("id"),
                    "success": False,
                    "error": str(exc)[:500],
                }
            )

    metric_rows = [
        row["metrics"]
        for row in rows
        if row.get("success") and isinstance(row.get("metrics"), dict) and row["metrics"]
    ]
    return {
        "dataset": payload.get("name") or path.stem,
        "scope": "whole_corpus",
        "user_id": uid,
        "n_cases": len(cases),
        "n_scored": len(metric_rows),
        "aggregate": summarize_metric_rows(metric_rows),
        "mean_latency_ms": (
            round(
                sum(float(r["latency_ms"]) for r in rows if r.get("success"))
                / max(1, sum(1 for r in rows if r.get("success"))),
                2,
            )
            if any(r.get("success") for r in rows)
            else None
        ),
        "cases": rows,
        "notes": {
            "fabricated_scores": False,
            "placeholder_warning": (
                "Template placeholders are skipped. Copy to whole_corpus.json "
                "with gold labels before claiming production metrics."
            ),
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/evals/ragas/datasets/whole_corpus_template.json"),
    )
    parser.add_argument("--user-id", default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/evals/ragas/reports/whole_corpus_retrieval.json"),
    )
    args = parser.parse_args(argv)
    report = run_dataset(args.dataset, user_id=args.user_id)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(args.out), "aggregate": report["aggregate"]}, indent=2))


if __name__ == "__main__":
    main()
