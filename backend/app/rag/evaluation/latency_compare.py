"""Compare single-doc vs whole-corpus retrieve latency (stage timings).

Usage (from backend/)::

    # Baseline (no BM25 cache / no parallel hybrid) then optimized defaults
    python -m app.rag.evaluation.latency_compare --mode before
    python -m app.rag.evaluation.latency_compare --mode after
    python -m app.rag.evaluation.latency_compare --mode both

Does not fabricate timings. Uses live Chroma + BM25 + optional Bedrock rerank.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


DEFAULT_QUERIES = [
    {
        "id": "xolair_dose_case",
        "query": (
            "A 35-year-old patient with allergic asthma, body weight 78 kg and "
            "pretreatment IgE 350 IU/mL was intentionally prescribed Xolair "
            "150 mg every 4 weeks. No adverse event was reported. Identify any "
            "adverse event, special situation, or off-label usage."
        ),
        "doc_name_substr": "xolair",
    },
    {
        "id": "lucentis_amd",
        "query": (
            "What is the recommended Lucentis dose and frequency for "
            "neovascular (wet) AMD?"
        ),
        "doc_name_substr": "lucentis",
    },
    {
        "id": "pregnancy_xolair",
        "query": "What does the Xolair label say about use during pregnancy?",
        "doc_name_substr": "xolair",
    },
]


def _percentile(values: Sequence[float], p: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    k = (len(ordered) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return round(ordered[f], 2)
    return round(ordered[f] + (ordered[c] - ordered[f]) * (k - f), 2)


def _summarize(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}
    nums = [float(v) for v in values]
    return {
        "n": len(nums),
        "mean": round(statistics.fmean(nums), 2),
        "p50": _percentile(nums, 50),
        "p95": _percentile(nums, 95),
        "min": round(min(nums), 2),
        "max": round(max(nums), 2),
    }


def _resolve_user_id(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    from app.database import SessionLocal
    from app.models import User

    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == "dev@genova.ai").first()
        if user is None:
            user = db.query(User).order_by(User.created_at.asc()).first()
        if user is None:
            raise SystemExit("No users found; pass --user-id")
        return str(user.id)
    finally:
        db.close()


def _resolve_doc_id(user_id: str, name_substr: str) -> Optional[str]:
    from app.database import SessionLocal
    from app.models import Document

    db = SessionLocal()
    try:
        rows = (
            db.query(Document)
            .filter(
                Document.user_id == user_id,
                Document.status == "ready",
                Document.is_deleted.is_(False),
            )
            .all()
        )
        needle = name_substr.lower()
        for row in rows:
            name = (getattr(row, "original_name", None) or getattr(row, "filename", "") or "").lower()
            if needle in name:
                return str(row.id)
        return str(rows[0].id) if rows else None
    finally:
        db.close()


def _apply_mode(mode: str) -> Dict[str, Any]:
    """Configure BM25/retriever knobs for before/after A/B."""
    from app.rag.retrieval import bm25 as bm25_mod
    from app.rag.retrieval import retriever as retriever_mod

    bm25_mod.clear_bm25_cache()
    applied: Dict[str, Any] = {"mode": mode}
    if mode == "before":
        bm25_mod.settings.BM25_CACHE_MAX_ENTRIES = 0
        bm25_mod.settings.BM25_QUERY_WORKERS = 1
        retriever_mod.settings.RETRIEVAL_PARALLEL_HYBRID = False
        # Keep RERANK_MAX_CANDIDATES high so baseline matches prior behavior.
        retriever_mod.settings.RERANK_MAX_CANDIDATES = 1000
        applied.update(
            {
                "BM25_CACHE_MAX_ENTRIES": 0,
                "BM25_QUERY_WORKERS": 1,
                "RETRIEVAL_PARALLEL_HYBRID": False,
                "RERANK_MAX_CANDIDATES": 1000,
            }
        )
    else:
        # Optimized defaults (also safe if already set in config).
        bm25_mod.settings.BM25_CACHE_MAX_ENTRIES = 512
        bm25_mod.settings.BM25_QUERY_WORKERS = 8
        retriever_mod.settings.RETRIEVAL_PARALLEL_HYBRID = True
        retriever_mod.settings.RERANK_MAX_CANDIDATES = 80
        applied.update(
            {
                "BM25_CACHE_MAX_ENTRIES": 512,
                "BM25_QUERY_WORKERS": 8,
                "RETRIEVAL_PARALLEL_HYBRID": True,
                "RERANK_MAX_CANDIDATES": 80,
            }
        )
    return applied


def _run_one(
    *,
    query: str,
    user_id: str,
    document_id: Optional[str],
) -> Dict[str, Any]:
    from app.rag.retrieval.bm25 import bm25_cache_stats, clear_bm25_cache
    from app.rag.retrieval.retriever import get_last_retrieve_timings, retrieve

    # Cold BM25 path for first call of a mode; warm on repeats.
    t0 = time.perf_counter()
    chunks = retrieve(
        query=query,
        user_id=user_id,
        document_id=document_id,
        document_ids=None,
        top_k=None,
        infer_filters=False,
    )
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    timings = get_last_retrieve_timings() or {}
    return {
        "wall_ms": wall_ms,
        "timings": timings,
        "chunk_ids": [str(c.get("id")) for c in chunks if c.get("id") is not None],
        "doc_ids": sorted(
            {
                str(c.get("document_id"))
                for c in chunks
                if c.get("document_id") is not None
            }
        ),
        "bm25_cache": bm25_cache_stats(),
        "n_chunks": len(chunks),
    }


def run_bench(
    *,
    mode: str,
    user_id: str,
    queries: Sequence[Dict[str, Any]],
    repeats: int,
    warmup: int,
) -> Dict[str, Any]:
    from app.rag.retrieval.bm25 import clear_bm25_cache

    applied = _apply_mode(mode)
    rows: List[Dict[str, Any]] = []

    for case in queries:
        doc_id = _resolve_doc_id(user_id, str(case.get("doc_name_substr") or ""))
        q = str(case["query"])
        case_row: Dict[str, Any] = {
            "id": case.get("id"),
            "query": q,
            "document_id": doc_id,
            "single_doc": {"runs": []},
            "whole_corpus": {"runs": []},
        }

        for scope, scoped_doc in (("single_doc", doc_id), ("whole_corpus", None)):
            if scope == "single_doc" and not scoped_doc:
                case_row[scope]["error"] = "no_matching_document"
                continue
            clear_bm25_cache()
            # Warmup (not scored)
            for _ in range(max(0, warmup)):
                _run_one(query=q, user_id=user_id, document_id=scoped_doc)
            runs = []
            for i in range(max(1, repeats)):
                # First scored repeat stays cold-cache for "before"; "after"
                # benefits from warmup above + prior repeats.
                if mode == "before" or i == 0:
                    clear_bm25_cache()
                runs.append(
                    _run_one(query=q, user_id=user_id, document_id=scoped_doc)
                )
            walls = [r["wall_ms"] for r in runs]
            stage_keys = set()
            for r in runs:
                stage_keys.update((r.get("timings") or {}).get("stages_ms", {}).keys())
            stage_summary = {}
            for key in sorted(stage_keys):
                vals = [
                    float((r.get("timings") or {}).get("stages_ms", {}).get(key) or 0)
                    for r in runs
                ]
                stage_summary[key] = _summarize(vals)
            case_row[scope] = {
                "runs": runs,
                "wall_ms": _summarize(walls),
                "stages_ms": stage_summary,
                "chunk_ids_first": runs[0]["chunk_ids"] if runs else [],
                "doc_ids_first": runs[0]["doc_ids"] if runs else [],
            }
        rows.append(case_row)

    # Aggregate whole-corpus vs single-doc walls
    single_walls = [
        float(r["single_doc"]["wall_ms"]["mean"])
        for r in rows
        if r.get("single_doc", {}).get("wall_ms", {}).get("mean") is not None
    ]
    whole_walls = [
        float(r["whole_corpus"]["wall_ms"]["mean"])
        for r in rows
        if r.get("whole_corpus", {}).get("wall_ms", {}).get("mean") is not None
    ]
    return {
        "mode": mode,
        "applied_settings": applied,
        "user_id": user_id,
        "repeats": repeats,
        "warmup": warmup,
        "aggregate": {
            "single_doc_wall_ms": _summarize(single_walls),
            "whole_corpus_wall_ms": _summarize(whole_walls),
            "whole_over_single_ratio": (
                round(statistics.fmean(whole_walls) / statistics.fmean(single_walls), 3)
                if single_walls and whole_walls and statistics.fmean(single_walls) > 0
                else None
            ),
        },
        "cases": rows,
        "fabricated": False,
    }


def _quality_overlap(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    """Jaccard overlap of first-run chunk ids per case/scope."""
    out = []
    before_cases = {c.get("id"): c for c in before.get("cases") or []}
    for after_case in after.get("cases") or []:
        cid = after_case.get("id")
        b = before_cases.get(cid) or {}
        for scope in ("single_doc", "whole_corpus"):
            a_ids = set((after_case.get(scope) or {}).get("chunk_ids_first") or [])
            b_ids = set((b.get(scope) or {}).get("chunk_ids_first") or [])
            if not a_ids and not b_ids:
                continue
            inter = len(a_ids & b_ids)
            union = len(a_ids | b_ids) or 1
            out.append(
                {
                    "id": cid,
                    "scope": scope,
                    "jaccard": round(inter / union, 3),
                    "before_n": len(b_ids),
                    "after_n": len(a_ids),
                    "intersection": inter,
                }
            )
    return {"chunk_id_jaccard": out}


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("before", "after", "both"), default="both")
    parser.add_argument("--user-id", default=None)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/evals/latency"),
    )
    args = parser.parse_args(argv)

    user_id = _resolve_user_id(args.user_id)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    modes = ["before", "after"] if args.mode == "both" else [args.mode]
    reports = {}
    for mode in modes:
        report = run_bench(
            mode=mode,
            user_id=user_id,
            queries=DEFAULT_QUERIES,
            repeats=args.repeats,
            warmup=args.warmup,
        )
        path = args.out_dir / f"latency_{mode}.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        reports[mode] = report
        print(f"Wrote {path}")
        print(json.dumps(report["aggregate"], indent=2))

    if "before" in reports and "after" in reports:
        quality = _quality_overlap(reports["before"], reports["after"])
        summary = {
            "before": reports["before"]["aggregate"],
            "after": reports["after"]["aggregate"],
            "quality": quality,
            "fabricated": False,
        }
        path = args.out_dir / "latency_before_after_summary.json"
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote {path}")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
