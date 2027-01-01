"""Owner-scoped AI traces for MedDRA mapping jobs."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from app.meddra import db, mapping_jobs

DESCRIPTIONS = {
    "resolve": "Loads the MedDRA 29.0 dictionary and determines whether each input is a single term, an explicit list, or a case narrative.",
    "extract": "Uses explicit terms directly. For case narratives, the language model extracts adverse events, symptoms, and special situations, and excludes symptoms the patient did not experience.",
    "optimize": "Rewrites extracted terms as standard medical search queries. Exact and hyphen-equivalent matches to official MedDRA terms are kept.",
    "retrieve": "Finds candidate Lowest Level Terms (LLTs) in MedDRA 29.0 using dictionary matching and semantic vector search.",
    "select": "Chooses the best candidate for each term. Exact dictionary matches are selected directly; other terms are sent to the language model or reused from the cache.",
    "validate": "Checks that each selected LLT is current in MedDRA 29.0 and verifies its Preferred Term and hierarchy up to the System Organ Class.",
    "complete": "Confirms that the dictionary has not changed and saves the suggested mappings for human review.",
}


def _elapsed(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    try:
        return max(0, round((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() * 1000, 1))
    except ValueError:
        return None


def _reconstructed(payload: dict[str, Any], result: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Recover available details from the saved result of an earlier mapping."""
    if not result:
        return []
    results = result.get("results") or []
    version = (result.get("release") or {}).get("version")
    sources = payload.get("sources") or []
    mode = result.get("input_type")
    events: list[dict[str, Any]] = []

    def add(stage: str, event: str, **data: Any) -> None:
        events.append({"stage": stage, "event": event, "reconstructed": True, **data})

    add("resolve", "input_modes", dictionary_version=version, ai_extraction=payload.get("use_ai"),
        inputs=[
            {"row": s.get("row"), "text": s.get("text"),
             "input_type": mode if mode != "mixed" else None}
            for s in sources
        ])
    add("extract", "extracted_events", events=[
        {"row": r.get("row"), "original_text": r.get("extracted_term"),
         "context": r.get("context"), "status": r.get("status"),
         "reason": r.get("rationale") if not r.get("selected") else ""}
        for r in results
    ], negated_events=result.get("negated_events") or [])
    add("optimize", "optimized_queries", queries=[
        {"id": i, "original_text": r.get("extracted_term"), "query": r.get("normalized_term"),
         "status": r.get("status"),
         "method": "Exact dictionary match" if r.get("match_type") == "exact" else None}
        for i, r in enumerate(results)
    ])

    retrieval = []
    for i, r in enumerate(results):
        selected = r.get("selected")
        candidates = []
        if selected:
            candidates.append({
                "code": selected.get("llt_code"), "term": selected.get("llt_name"),
                "pt_code": selected.get("pt_code"), "pt_name": selected.get("pt_name"),
                "match_method": r.get("match_type"), "score": None,
            })
        candidates.extend(r.get("alternatives") or [])
        if candidates:
            retrieval.append({"id": i, "query": r.get("normalized_term"), "candidates": candidates})
    add("retrieve", "retrieval", items=retrieval)
    add("select", "selections", items=[
        {
            "id": i,
            "original_text": r.get("extracted_term"),
            "selected_code": (r.get("selected") or {}).get("llt_code"),
            "selected_term": (r.get("selected") or {}).get("llt_name"),
            "pt_code": (r.get("selected") or {}).get("pt_code"),
            "pt_name": (r.get("selected") or {}).get("pt_name"),
            "confidence": r.get("confidence"),
            "rationale": r.get("rationale"),
            "method": "Exact dictionary match" if r.get("match_type") == "exact"
            else "Semantic match" if r.get("selected") else "No selection",
        }
        for i, r in enumerate(results)
    ])
    add("validate", "validation", dictionary_version=version, items=[
        {
            "original_text": r.get("extracted_term"),
            "row": r.get("row"),
            "status": r.get("status"),
            "validated": bool((r.get("selected") or {}).get("validated")),
            "llt_code": (r.get("selected") or {}).get("llt_code"),
            "llt_name": (r.get("selected") or {}).get("llt_name"),
            "pt_code": (r.get("selected") or {}).get("pt_code"),
            "pt_name": (r.get("selected") or {}).get("pt_name"),
            "primary_path": (r.get("selected") or {}).get("primary_path"),
            "secondary_paths": (r.get("selected") or {}).get("secondary_paths") or [],
            "warnings": r.get("warnings") or [],
            "reason": r.get("rationale") if not r.get("selected") else "",
        }
        for r in results
    ])
    add("complete", "completed", session_id=result.get("session_id"), total=len(results),
        mapped=sum(r.get("status") == "mapped" for r in results),
        negated=len(result.get("negated_events") or []),
        review_status="Suggested — pending human review")
    return events


def _tokens(usage: dict[str, Any], key: str) -> int:
    value = usage.get(key, 0)
    return int(value) if isinstance(value, (int, float)) else 0


def get_trace(job_id: str, user_id: int | None) -> dict[str, Any]:
    # Read a consistent snapshot while a worker may be finishing.
    with mapping_jobs._lock:
        job = mapping_jobs.get_job(job_id, user_id)
        row = db.query_one("SELECT input_json, debug_json FROM mapping_jobs WHERE id=?", (job_id,))
        ctl = mapping_jobs._controls.get(job_id)
        saved = json.loads(row["debug_json"]) if row["debug_json"] else None
        events: list[dict[str, Any]] = []
        recorded = bool(saved)
        if ctl and job["status"] not in mapping_jobs.TERMINAL:
            with ctl.lock:
                events = list(ctl.events)
                recorded = ctl.capture
            saved = None
        elif saved:
            events = list(saved.get("events") or [])

    payload = json.loads(row["input_json"])
    result = job.get("result")
    reconstructed = False
    if job["status"] == "completed" and result:
        present = {e.get("event") for e in events}
        for event in _reconstructed(payload, result):
            if event["event"] not in present:
                events.append(event)
                reconstructed = True

    calls = []
    usages: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for event in events:
        key = (event.get("stage", ""), event.get("purpose", ""))
        if event.get("event") == "llm_usage":
            usages.setdefault(key, []).append(event)
        elif event.get("event") == "llm_exchange":
            usage_events = usages.pop(key, [])
            usage: dict[str, Any] = {}
            for u in usage_events:
                for field in ("inputTokens", "outputTokens", "totalTokens"):
                    usage[field] = usage.get(field, 0) + _tokens(u.get("usage") or {}, field)
            call = {
                "stage": event.get("stage"),
                "purpose": event.get("purpose"),
                "model": event.get("model"),
                "provider": event.get("provider") or ("bedrock" if usage_events else None),
                "status": event.get("status") or "completed",
                "error": event.get("error"),
                "attempts": event.get("attempts"),
                "duration_ms": event.get("duration_ms"),
                "input_tokens": usage.get("inputTokens") if usage_events else None,
                "output_tokens": usage.get("outputTokens") if usage_events else None,
                "total_tokens": usage.get("totalTokens") if usage_events else None,
                "provider_request_ids": [
                    u["provider_request_id"] for u in usage_events if u.get("provider_request_id")
                ],
            }
            if job["debug_enabled"]:
                if "prompt" in event:
                    call["prompt"] = event["prompt"]
                if "response" in event:
                    call["response"] = event["response"]
            calls.append(call)

    usage_all = [e.get("usage") or {} for e in events if e.get("event") == "llm_usage"]
    duration = saved.get("duration_ms") if saved else None
    if duration is None and job["status"] in mapping_jobs.TERMINAL:
        duration = _elapsed(job["created_at"], job["updated_at"])

    stages = [
        {**stage, "description": DESCRIPTIONS.get(stage["key"], "")}
        for stage in job["stages"]
    ]
    detail_events = [
        e for e in events if e.get("event") not in {"llm_exchange", "llm_usage"}
    ]
    models = list(dict.fromkeys(c["model"] for c in calls if c.get("model")))
    return {
        "id": job["id"],
        "trace_id": job["id"],
        "request_id": job["request_id"],
        "status": job["status"],
        "source": job["source"],
        "filename": payload.get("filename"),
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
        "duration_ms": duration,
        "inputs": [{"row": s.get("row"), "text": s.get("text")} for s in payload.get("sources") or []],
        "prompts_saved": job["debug_enabled"],
        "recorded": recorded,
        "reconstructed": reconstructed,
        "stages": stages,
        "events": detail_events,
        "llm_calls": calls,
        "models": models,
        "input_tokens": sum(_tokens(u, "inputTokens") for u in usage_all) if usage_all else None,
        "output_tokens": sum(_tokens(u, "outputTokens") for u in usage_all) if usage_all else None,
        "total_tokens": sum(_tokens(u, "totalTokens") for u in usage_all) if usage_all else None,
        "cache_hits": sum(e.get("event") == "cache_hit" for e in events),
        "error": job["error"],
        "results": (result or {}).get("results", []),
    }


def list_traces(user_id: int | None, q: str = "", status: str = "",
                limit: int = 20, offset: int = 0) -> dict[str, Any]:
    conditions = ["user_id IS ?"]
    params: list[Any] = [user_id]
    if status:
        conditions.append("status = ?")
        params.append(status)
    if q.strip():
        conditions.append(
            """(instr(lower(id), lower(?)) > 0 OR instr(lower(request_id), lower(?)) > 0
                OR instr(lower(coalesce(json_extract(input_json, '$.filename'), '')), lower(?)) > 0
                OR EXISTS (
                    SELECT 1 FROM json_each(mapping_jobs.input_json, '$.sources') AS source
                    WHERE instr(lower(coalesce(json_extract(source.value, '$.text'), '')), lower(?)) > 0
                ))"""
        )
        params.extend([q.strip()] * 4)
    where = " AND ".join(conditions)
    total = db.query_one(f"SELECT COUNT(*) AS n FROM mapping_jobs WHERE {where}", params)["n"]
    rows = db.query(
        f"""SELECT id, request_id, source, status, stages_json, error_json, created_at, updated_at,
                   json_extract(input_json, '$.sources[0].text') AS first_input,
                   json_array_length(input_json, '$.sources') AS input_count,
                   json_extract(input_json, '$.filename') AS filename,
                   json_extract(debug_json, '$.duration_ms') AS duration_ms
            FROM mapping_jobs WHERE {where}
            ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?""",
        [*params, limit, offset],
    )
    items = []
    for row in rows:
        stages = json.loads(row["stages_json"])
        duration = row["duration_ms"]
        if duration is None and row["status"] in mapping_jobs.TERMINAL:
            duration = _elapsed(row["created_at"], row["updated_at"])
        error = json.loads(row["error_json"]) if row["error_json"] else None
        items.append({
            "id": row["id"],
            "trace_id": row["id"],
            "request_id": row["request_id"],
            "source": row["source"],
            "status": row["status"],
            "input": (row["first_input"] or "")[:300],
            "input_count": row["input_count"],
            "filename": row["filename"],
            "created_at": row["created_at"],
            "duration_ms": duration,
            "completed_steps": sum(s.get("status") == "completed" for s in stages),
            "total_steps": len(stages),
            "error": error.get("message") if error else None,
        })
    return {"items": items, "total": total, "limit": limit, "offset": offset}
