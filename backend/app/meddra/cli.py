"""CLI for ingestion, embeddings, and evaluation."""

from __future__ import annotations

import argparse
import json
import time

from app.meddra.db import init_db
from app.meddra.hierarchy import active_release
from app.meddra.index_embeddings import generate_embeddings
from app.meddra.ingest import ingest_meddra
from app.meddra.logging_setup import setup_logging
from app.meddra.retrieval import clear_cache, hybrid_search


EVAL_CASES = [
    {"query": "Headache", "expected": "10019211"},
    {"query": "Nausea", "expected": "10028813"},
    {"query": "Vomiting", "expected": "10047700"},
    {"query": "Chest pain", "expected": "10008479"},
    {"query": "Shortness of breath", "expected": "10040604"},
    {"query": "Heart attack", "expected": "10019250"},
    {"query": "Fever", "expected": "10016558"},
    {"query": "Rash", "expected": "10037844"},
    {"query": "Diarrhoea", "expected": "10012735"},
    {"query": "Fatigue", "expected": "10016256"},
    {"query": "10019211", "expected": "10019211"},
]


def cmd_ingest(args: argparse.Namespace) -> None:
    init_db()
    report = ingest_meddra(args.source)
    print(json.dumps(report, indent=2))


def cmd_embed(args: argparse.Namespace) -> None:
    setup_logging()
    init_db()
    release = active_release(args.release)
    levels = tuple(item.strip().upper() for item in args.levels.split(","))
    result = generate_embeddings(
        int(release["id"]),
        release["version"],
        levels=levels,
        limit=args.limit,
        provider=args.provider,
        resume=args.resume,
    )
    clear_cache()
    print(json.dumps(result, indent=2))


def cmd_eval(args: argparse.Namespace) -> None:
    init_db()
    release = active_release(args.release)
    release_id = int(release["id"])
    hits_at_1 = 0
    hits_at_k = 0
    latencies = []
    details = []
    for case in EVAL_CASES:
        start = time.perf_counter()
        results = hybrid_search(case["query"], release_id, levels=["LLT", "PT"], limit=args.k)
        latencies.append((time.perf_counter() - start) * 1000)
        codes = [row["code"] for row in results]
        top1 = codes[0] == case["expected"] if codes else False
        topk = case["expected"] in codes
        hits_at_1 += int(top1)
        hits_at_k += int(topk)
        details.append({"query": case["query"], "expected": case["expected"], "got": codes[: args.k], "top1": top1, "topk": topk})
    n = len(EVAL_CASES)
    report = {
        "n": n,
        "top1": hits_at_1 / n,
        "topk": hits_at_k / n,
        "k": args.k,
        "latency_ms_avg": sum(latencies) / n,
        "cases": details,
        "note": "These figures measure exact/lexical retrieval on official MedDRA terms, not clinical coding accuracy.",
    }
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Medical Coding Agent CLI")
    sub = parser.add_subparsers(required=True)

    ingest = sub.add_parser("ingest", help="Ingest a MedDRA ASCII directory or ZIP")
    ingest.add_argument("--source", default=None)
    ingest.set_defaults(func=cmd_ingest)

    embed = sub.add_parser("embed", help="Generate terminology embeddings")
    embed.add_argument("--release", default=None)
    embed.add_argument("--levels", default="PT,LLT")
    embed.add_argument("--limit", type=int, default=None)
    embed.add_argument("--provider", default=None)
    embed.add_argument("--resume", action="store_true")
    embed.set_defaults(func=cmd_embed)

    evaluate = sub.add_parser("eval", help="Run terminology retrieval checks")
    evaluate.add_argument("--release", default=None)
    evaluate.add_argument("--k", type=int, default=5)
    evaluate.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
