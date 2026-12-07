"""Admin AI monitoring aggregates derived from persisted AI traces + usage ledger.

Retrieval quality metrics (Recall@K, MRR, NDCG from gold labels) are never
invented from ordinary production traffic — they stay null until a labeled
evaluation run exists.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy.orm import Session

from app.models import AITrace, LLMUsage


def _parse_meta(raw: Optional[str]) -> Dict[str, Any]:
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _percentile(sorted_vals: Sequence[float], p: float) -> Optional[float]:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_vals[lo])
    weight = rank - lo
    return float(sorted_vals[lo] * (1 - weight) + sorted_vals[hi] * weight)


def _mean(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return round(sum(vals) / len(vals), 3)


def build_ai_monitoring(
    db: Session,
    *,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    provider: Optional[str] = None,
    request_type: Optional[str] = None,
    status: Optional[str] = None,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Aggregate AI performance / cost / compaction / reliability cards."""
    now = datetime.now(timezone.utc)
    if end is None:
        end = now
    if start is None:
        start = end - timedelta(days=30)

    q = db.query(AITrace).filter(
        AITrace.created_at >= start,
        AITrace.created_at <= end,
    )
    if provider:
        q = q.filter(AITrace.provider == provider)
    if request_type:
        q = q.filter(AITrace.request_type == request_type)
    if status:
        q = q.filter(AITrace.status == status)
    if user_id:
        q = q.filter(AITrace.user_id == user_id)

    rows: List[AITrace] = q.all()

    durations: List[float] = []
    retrieval_ms: List[float] = []
    rerank_ms: List[float] = []
    hydrate_ms: List[float] = []
    generation_ms: List[float] = []
    compaction_before: List[float] = []
    compaction_after: List[float] = []
    compaction_ratios: List[float] = []
    compaction_latency: List[float] = []
    compaction_events = 0
    compaction_failures = 0
    single_doc = 0
    whole_corpus = 0
    status_counts: Counter = Counter()
    error_stages: Counter = Counter()
    daily_volume: Dict[str, int] = defaultdict(int)
    daily_latency: Dict[str, List[float]] = defaultdict(list)
    daily_cost: Dict[str, float] = defaultdict(float)
    daily_tokens_in: Dict[str, int] = defaultdict(int)
    daily_tokens_out: Dict[str, int] = defaultdict(int)
    daily_compaction: Dict[str, int] = defaultdict(int)
    stage_sum: Dict[str, List[float]] = defaultdict(list)
    unique_users = set()

    today = now.date().isoformat()
    queries_today = 0

    for row in rows:
        status_counts[str(row.status or "unknown")] += 1
        if row.user_id:
            unique_users.add(str(row.user_id))
        day = (row.created_at or now).astimezone(timezone.utc).date().isoformat()
        daily_volume[day] += 1
        if day == today:
            queries_today += 1

        if row.document_id:
            single_doc += 1
        else:
            whole_corpus += 1

        if row.duration_ms is not None:
            durations.append(float(row.duration_ms))
            daily_latency[day].append(float(row.duration_ms))

        if row.input_tokens:
            daily_tokens_in[day] += int(row.input_tokens)
        if row.output_tokens:
            daily_tokens_out[day] += int(row.output_tokens)

        meta = _parse_meta(row.metadata_json)
        stages = meta.get("retrieval_stages_ms") or {}
        if isinstance(stages, dict):
            if stages.get("total_ms") is not None:
                retrieval_ms.append(float(stages["total_ms"]))
                stage_sum["retrieval"].append(float(stages["total_ms"]))
            if stages.get("rerank_ms") is not None:
                rerank_ms.append(float(stages["rerank_ms"]))
                stage_sum["rerank"].append(float(stages["rerank_ms"]))
            if stages.get("table_hydrate_ms") is not None:
                hydrate_ms.append(float(stages["table_hydrate_ms"]))
                stage_sum["hydrate"].append(float(stages["table_hydrate_ms"]))
            if stages.get("chroma_bm25_parallel_ms") is not None:
                stage_sum["chroma_bm25_parallel"].append(
                    float(stages["chroma_bm25_parallel_ms"])
                )
            else:
                if stages.get("chroma_ms") is not None:
                    stage_sum["chroma"].append(float(stages["chroma_ms"]))
                if stages.get("bm25_ms") is not None:
                    stage_sum["bm25"].append(float(stages["bm25_ms"]))

        am = meta.get("answer_metrics") or {}
        if isinstance(am, dict) and am.get("generation_ms") is not None:
            generation_ms.append(float(am["generation_ms"]))
            stage_sum["generation"].append(float(am["generation_ms"]))

        compaction = meta.get("compaction") or {}
        if isinstance(compaction, dict) and compaction.get("triggered"):
            compaction_events += 1
            daily_compaction[day] += 1
            if compaction.get("tokens_before") is not None:
                compaction_before.append(float(compaction["tokens_before"]))
            if compaction.get("tokens_after") is not None:
                compaction_after.append(float(compaction["tokens_after"]))
            if compaction.get("compression_ratio") is not None:
                compaction_ratios.append(float(compaction["compression_ratio"]))
            summarizer = compaction.get("summarizer") or {}
            if isinstance(summarizer, dict):
                if summarizer.get("latency_ms") is not None:
                    compaction_latency.append(float(summarizer["latency_ms"]))
                if summarizer.get("error") or summarizer.get("fallback_digest"):
                    compaction_failures += 1
            if compaction.get("error"):
                compaction_failures += 1

        if row.status == "failed":
            reason = (row.error_summary or row.early_exit_reason or "unknown")[:80]
            error_stages[reason] += 1

    sorted_durations = sorted(durations)
    success = int(status_counts.get("success", 0))
    failed = int(status_counts.get("failed", 0))
    partial = int(status_counts.get("partial", 0))
    total = len(rows)

    uq = db.query(LLMUsage).filter(
        LLMUsage.created_at >= start,
        LLMUsage.created_at <= end,
    )
    if provider:
        uq = uq.filter(LLMUsage.provider == provider)
    if user_id:
        uq = uq.filter(LLMUsage.user_id == user_id)
    usage_rows: List[LLMUsage] = uq.all()

    total_cost = 0.0
    cost_known = 0
    input_tokens = 0
    output_tokens = 0
    rerank_cost = 0.0
    for u in usage_rows:
        if u.estimated_cost_usd is not None:
            total_cost += float(u.estimated_cost_usd)
            cost_known += 1
            day = (u.created_at or now).astimezone(timezone.utc).date().isoformat()
            daily_cost[day] += float(u.estimated_cost_usd)
        if u.input_tokens:
            input_tokens += int(u.input_tokens)
        if u.output_tokens:
            output_tokens += int(u.output_tokens)
        if (u.usage_type or "").lower() in {"rerank", "bedrock_rerank"}:
            if u.estimated_cost_usd is not None:
                rerank_cost += float(u.estimated_cost_usd)

    span_days = max(1, (end.date() - start.date()).days + 1)
    avg_daily_cost = total_cost / span_days if cost_known else None
    est_monthly = (avg_daily_cost * 30) if avg_daily_cost is not None else None

    def _series(keys: set, getter) -> List[Dict[str, Any]]:
        out = []
        for day in sorted(keys):
            out.append({"date": day, **getter(day)})
        return out

    all_days = (
        set(daily_volume)
        | set(daily_latency)
        | set(daily_cost)
        | set(daily_tokens_in)
        | set(daily_tokens_out)
        | set(daily_compaction)
    )

    return {
        "filters": {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "provider": provider,
            "request_type": request_type,
            "status": status,
            "user_id": user_id,
        },
        "usage": {
            "total_queries": total,
            "queries_today": queries_today,
            "unique_active_users": len(unique_users),
            "single_document_queries": single_doc,
            "whole_corpus_queries": whole_corpus,
        },
        "performance": {
            "avg_response_latency_ms": _mean(durations),
            "p50_latency_ms": _percentile(sorted_durations, 50),
            "p95_latency_ms": _percentile(sorted_durations, 95),
            "avg_retrieval_latency_ms": _mean(retrieval_ms),
            "avg_reranking_latency_ms": _mean(rerank_ms),
            "avg_sql_hydration_latency_ms": _mean(hydrate_ms),
            "avg_llm_generation_latency_ms": _mean(generation_ms),
        },
        "cost": {
            "estimated_total_usd": round(total_cost, 6) if cost_known else None,
            "avg_cost_per_query_usd": (
                round(total_cost / max(1, cost_known), 6) if cost_known else None
            ),
            "bedrock_reranking_cost_usd": round(rerank_cost, 6) if rerank_cost else None,
            "llm_input_tokens": input_tokens,
            "llm_output_tokens": output_tokens,
            "estimated_daily_usd": round(avg_daily_cost, 6)
            if avg_daily_cost is not None
            else None,
            "estimated_monthly_usd": round(est_monthly, 6)
            if est_monthly is not None
            else None,
            "note": (
                "Costs are estimated from the usage ledger / pricing registry "
                "— not an AWS bill."
            ),
        },
        "retrieval_quality": {
            "recall_at_5": None,
            "recall_at_10": None,
            "recall_at_20": None,
            "precision_at_k": None,
            "mrr": None,
            "ndcg_at_10": None,
            "retrieval_failure_rate": (
                round(failed / total, 4) if total else None
            ),
            "note": (
                "Labeled evaluation metrics (Recall@K, Precision@K, MRR, NDCG) "
                "are only computed from gold evaluation datasets. They are not "
                "derived from ordinary production queries. "
                "retrieval_failure_rate is operational (failed traces / total)."
            ),
        },
        "conversation_memory": {
            "total_compaction_events": compaction_events,
            "avg_tokens_before": _mean(compaction_before),
            "avg_tokens_after": _mean(compaction_after),
            "avg_compression_ratio": _mean(compaction_ratios),
            "avg_summarization_latency_ms": _mean(compaction_latency),
            "compaction_failure_rate": (
                round(compaction_failures / compaction_events, 4)
                if compaction_events
                else None
            ),
        },
        "reliability": {
            "successful_queries": success,
            "failed_queries": failed,
            "partial_queries": partial,
            "bedrock_failures": sum(
                1
                for r in rows
                if r.status == "failed"
                and (r.provider or "").lower() == "bedrock"
            ),
            "embedding_failures": sum(
                v for k, v in error_stages.items() if "embed" in k.lower()
            ),
            "sql_hydration_failures": sum(
                v for k, v in error_stages.items() if "hydrat" in k.lower()
            ),
            "llm_timeouts": sum(
                v for k, v in error_stages.items() if "timeout" in k.lower()
            ),
        },
        "charts": {
            "query_volume": _series(
                all_days, lambda d: {"count": daily_volume.get(d, 0)}
            ),
            "latency": _series(
                all_days,
                lambda d: {
                    "avg_ms": _mean(daily_latency.get(d, [])),
                    "p95_ms": _percentile(sorted(daily_latency.get(d, [])), 95),
                },
            ),
            "cost_per_day": _series(
                all_days,
                lambda d: {"estimated_cost_usd": round(daily_cost.get(d, 0.0), 6)},
            ),
            "tokens": _series(
                all_days,
                lambda d: {
                    "input_tokens": daily_tokens_in.get(d, 0),
                    "output_tokens": daily_tokens_out.get(d, 0),
                },
            ),
            "stage_latency_avg_ms": {
                k: _mean(v) for k, v in stage_sum.items() if v
            },
            "single_vs_whole_corpus": {
                "single_document": single_doc,
                "whole_corpus": whole_corpus,
            },
            "compaction_frequency": _series(
                all_days, lambda d: {"count": daily_compaction.get(d, 0)}
            ),
            "errors_by_stage": [
                {"stage": k, "count": v}
                for k, v in error_stages.most_common(20)
            ],
        },
    }
