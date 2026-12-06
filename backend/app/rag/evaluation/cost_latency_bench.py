"""Cost + latency A/B for rerank pools and optimized retrieve path.

Usage (from backend/)::

    python -m app.rag.evaluation.cost_latency_bench --pools 40,60,80
    python -m app.rag.evaluation.cost_latency_bench --mode optimized

Uses the live local corpus. Does not fabricate recall gold — reports
ranking overlap / NDCG proxy from Bedrock scores and stage timings +
estimated rerank cost from ``app.pricing``.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from app.rag.evaluation.latency_compare import (
    DEFAULT_QUERIES,
    _percentile,
    _resolve_doc_id,
    _resolve_user_id,
    _summarize,
)


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return round(len(sa & sb) / max(1, len(sa | sb)), 3)


def _run_retrieve(
    *,
    query: str,
    user_id: str,
    document_id: Optional[str],
    rerank_cap: int,
    adaptive: bool,
) -> Dict[str, Any]:
    from app.rag.retrieval import retriever as retriever_mod
    from app.rag.retrieval.bm25 import clear_bm25_cache
    from app.rag.retrieval.reranker import clear_rerank_cache, get_last_rerank_meta
    from app.rag.retrieval.retriever import get_last_retrieve_timings, retrieve

    retriever_mod.settings.RERANK_MAX_CANDIDATES = rerank_cap
    retriever_mod.settings.RERANK_ADAPTIVE_CANDIDATES = adaptive
    clear_bm25_cache()
    # Keep cache for warm repeats inside a pool; clear between pool sizes.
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
    meta = get_last_rerank_meta()
    return {
        "wall_ms": wall_ms,
        "chunk_ids": [str(c.get("id")) for c in chunks if c.get("id")],
        "doc_ids": sorted(
            {
                str(c.get("document_id"))
                for c in chunks
                if c.get("document_id")
            }
        ),
        "timings": timings,
        "rerank_meta": meta,
        "ndcg_at_10": (
            (timings.get("rerank_meta") or {}).get("ndcg_at_10")
            if isinstance(timings.get("rerank_meta"), dict)
            else None
        ),
    }


def run_pool_sweep(
    *,
    user_id: str,
    pools: Sequence[int],
    repeats: int,
) -> Dict[str, Any]:
    from app.rag.retrieval.reranker import clear_rerank_cache

    rows: List[Dict[str, Any]] = []
    for case in DEFAULT_QUERIES:
        doc_id = _resolve_doc_id(user_id, str(case.get("doc_name_substr") or ""))
        q = str(case["query"])
        case_out: Dict[str, Any] = {"id": case.get("id"), "query": q, "pools": {}}
        baseline_ids: Dict[str, List[str]] = {}
        for pool in pools:
            clear_rerank_cache()
            scope_runs: Dict[str, List[Dict[str, Any]]] = {
                "single_doc": [],
                "whole_corpus": [],
            }
            for scope, scoped_doc in (("single_doc", doc_id), ("whole_corpus", None)):
                if scope == "single_doc" and not scoped_doc:
                    continue
                for i in range(max(1, repeats)):
                    if i == 0:
                        clear_rerank_cache()
                    scope_runs[scope].append(
                        _run_retrieve(
                            query=q,
                            user_id=user_id,
                            document_id=scoped_doc,
                            rerank_cap=pool,
                            adaptive=False,
                        )
                    )
            pool_summary: Dict[str, Any] = {}
            for scope, runs in scope_runs.items():
                if not runs:
                    continue
                walls = [r["wall_ms"] for r in runs]
                rerank_ms = [
                    float((r.get("timings") or {}).get("stages_ms", {}).get("rerank_ms") or 0)
                    for r in runs
                ]
                hydrate_ms = [
                    float(
                        (r.get("timings") or {}).get("stages_ms", {}).get(
                            "table_hydrate_ms"
                        )
                        or 0
                    )
                    for r in runs
                ]
                costs = [
                    r.get("rerank_meta", {}).get("estimated_cost_usd")
                    for r in runs
                    if r.get("rerank_meta", {}).get("estimated_cost_usd") is not None
                ]
                api_calls = [
                    int(r.get("rerank_meta", {}).get("api_calls") or 0) for r in runs
                ]
                ids = runs[0]["chunk_ids"]
                if pool == max(pools):
                    baseline_ids[scope] = ids
                pool_summary[scope] = {
                    "wall_ms": _summarize(walls),
                    "rerank_ms": _summarize(rerank_ms),
                    "hydrate_ms": _summarize(hydrate_ms),
                    "rerank_api_calls_mean": round(statistics.fmean(api_calls), 3),
                    "estimated_rerank_cost_usd_mean": (
                        round(statistics.fmean(costs), 8) if costs else None
                    ),
                    "chunk_ids_first": ids,
                    "jaccard_vs_max_pool": _jaccard(
                        ids, baseline_ids.get(scope) or ids
                    ),
                    "candidate_cap": pool,
                }
            # Fill jaccard after baseline recorded (max pool last).
            case_out["pools"][str(pool)] = pool_summary
        # Recompute jaccard now that max pool baseline exists.
        max_pool = str(max(pools))
        for pool in pools:
            for scope in ("single_doc", "whole_corpus"):
                block = case_out["pools"].get(str(pool), {}).get(scope)
                base = case_out["pools"].get(max_pool, {}).get(scope)
                if block and base:
                    block["jaccard_vs_max_pool"] = _jaccard(
                        block.get("chunk_ids_first") or [],
                        base.get("chunk_ids_first") or [],
                    )
        rows.append(case_out)
    return {
        "user_id": user_id,
        "pools": list(pools),
        "repeats": repeats,
        "cases": rows,
        "fabricated": False,
        "notes": (
            "Jaccard compares top retrieved chunk ids against the largest pool. "
            "No chunk-level gold labels on this desk — do not treat Jaccard as Recall@K."
        ),
    }


def run_optimized_vs_baseline(*, user_id: str, repeats: int) -> Dict[str, Any]:
    """Baseline = cap 80, adaptive off, no hydrate skip / no rerank cache warm.
    Optimized = adaptive on, hydrate skip on, caches on.
    """
    from app.rag.retrieval import retriever as retriever_mod
    from app.rag.retrieval.reranker import clear_rerank_cache
    from app.rag.table_rag.store import clear_table_sql_cache

    modes = {
        "baseline": {
            "RERANK_MAX_CANDIDATES": 80,
            "RERANK_ADAPTIVE_CANDIDATES": False,
            "TABLE_RAG_SKIP_HYDRATE_WITHOUT_TABLE_HITS": False,
            "RERANK_RESULT_CACHE_ENABLED": False,
            "HYDE_SKIP_WHEN_SCOPED": False,
        },
        "optimized": {
            "RERANK_MAX_CANDIDATES": 80,
            "RERANK_ADAPTIVE_CANDIDATES": True,
            "TABLE_RAG_SKIP_HYDRATE_WITHOUT_TABLE_HITS": True,
            "RERANK_RESULT_CACHE_ENABLED": True,
            "HYDE_SKIP_WHEN_SCOPED": True,
        },
    }
    out: Dict[str, Any] = {"user_id": user_id, "modes": {}, "fabricated": False}
    for mode, knobs in modes.items():
        for k, v in knobs.items():
            setattr(retriever_mod.settings, k, v)
        clear_rerank_cache()
        clear_table_sql_cache()
        mode_rows = []
        for case in DEFAULT_QUERIES:
            doc_id = _resolve_doc_id(user_id, str(case.get("doc_name_substr") or ""))
            q = str(case["query"])
            entry: Dict[str, Any] = {"id": case.get("id"), "scopes": {}}
            for scope, scoped_doc in (("single_doc", doc_id), ("whole_corpus", None)):
                if scope == "single_doc" and not scoped_doc:
                    continue
                runs = []
                for i in range(max(1, repeats)):
                    if mode == "baseline" or i == 0:
                        clear_rerank_cache()
                    runs.append(
                        _run_retrieve(
                            query=q,
                            user_id=user_id,
                            document_id=scoped_doc,
                            rerank_cap=int(knobs["RERANK_MAX_CANDIDATES"]),
                            adaptive=bool(knobs["RERANK_ADAPTIVE_CANDIDATES"]),
                        )
                    )
                walls = [r["wall_ms"] for r in runs]
                costs = [
                    r["rerank_meta"].get("estimated_cost_usd")
                    for r in runs
                    if r.get("rerank_meta", {}).get("estimated_cost_usd") is not None
                ]
                entry["scopes"][scope] = {
                    "wall_ms": _summarize(walls),
                    "rerank_ms": _summarize(
                        [
                            float(
                                (r.get("timings") or {})
                                .get("stages_ms", {})
                                .get("rerank_ms")
                                or 0
                            )
                            for r in runs
                        ]
                    ),
                    "hydrate_ms": _summarize(
                        [
                            float(
                                (r.get("timings") or {})
                                .get("stages_ms", {})
                                .get("table_hydrate_ms")
                                or 0
                            )
                            for r in runs
                        ]
                    ),
                    "estimated_rerank_cost_usd_mean": (
                        round(statistics.fmean(costs), 8) if costs else None
                    ),
                    "hydrate_skipped": (runs[0].get("timings") or {}).get(
                        "hydrate_skipped"
                    ),
                    "chunk_ids_first": runs[0]["chunk_ids"],
                    "api_calls_rerank_mean": round(
                        statistics.fmean(
                            [int(r.get("rerank_meta", {}).get("api_calls") or 0) for r in runs]
                        ),
                        3,
                    ),
                }
            mode_rows.append(entry)
        out["modes"][mode] = {"settings": knobs, "cases": mode_rows}
    # Quality overlap baseline vs optimized
    quality = []
    base_cases = {c["id"]: c for c in out["modes"]["baseline"]["cases"]}
    for opt in out["modes"]["optimized"]["cases"]:
        b = base_cases.get(opt["id"]) or {}
        for scope in ("single_doc", "whole_corpus"):
            a_ids = (opt.get("scopes") or {}).get(scope, {}).get("chunk_ids_first") or []
            b_ids = (b.get("scopes") or {}).get(scope, {}).get("chunk_ids_first") or []
            if not a_ids and not b_ids:
                continue
            quality.append(
                {
                    "id": opt["id"],
                    "scope": scope,
                    "jaccard": _jaccard(a_ids, b_ids),
                    "before_n": len(b_ids),
                    "after_n": len(a_ids),
                }
            )
    out["quality_chunk_jaccard"] = quality
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", default=None)
    parser.add_argument("--pools", default="40,60,80")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--mode",
        choices=("pools", "optimized", "both"),
        default="both",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/evals/latency"),
    )
    args = parser.parse_args(argv)
    user_id = _resolve_user_id(args.user_id)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in ("pools", "both"):
        pools = [int(x.strip()) for x in args.pools.split(",") if x.strip()]
        report = run_pool_sweep(user_id=user_id, pools=pools, repeats=args.repeats)
        path = args.out_dir / "rerank_pool_sweep.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {path}")

    if args.mode in ("optimized", "both"):
        report = run_optimized_vs_baseline(user_id=user_id, repeats=args.repeats)
        path = args.out_dir / "cost_latency_optimized.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {path}")
        # Compact summary
        summary = {"quality_chunk_jaccard": report.get("quality_chunk_jaccard"), "modes": {}}
        for mode, payload in (report.get("modes") or {}).items():
            walls = []
            costs = []
            for case in payload.get("cases") or []:
                for scope, block in (case.get("scopes") or {}).items():
                    if block.get("wall_ms", {}).get("mean") is not None:
                        walls.append(float(block["wall_ms"]["mean"]))
                    if block.get("estimated_rerank_cost_usd_mean") is not None:
                        costs.append(float(block["estimated_rerank_cost_usd_mean"]))
            summary["modes"][mode] = {
                "mean_wall_ms": round(statistics.fmean(walls), 2) if walls else None,
                "p50_wall_ms": _percentile(walls, 50) if walls else None,
                "p95_wall_ms": _percentile(walls, 95) if walls else None,
                "mean_estimated_rerank_cost_usd": (
                    round(statistics.fmean(costs), 8) if costs else None
                ),
            }
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
