"""Coding workflow: extract, retrieve, rank, validate. LLM output is never final."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from app.meddra import db
from app.meddra.hierarchy import active_release, hierarchy_for_code, lookup_term
from app.meddra.llm import explain_candidates, extract_concepts_llm
from app.meddra.normalize import content_tokens, ngrams, normalize_phrase
from app.meddra.retrieval import _release_cache, exact_term, hybrid_search


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def extract_concepts(narrative: str, release_id: int) -> list[dict[str, Any]]:
    cache = _release_cache(release_id)
    tokens = content_tokens(narrative)
    found: dict[str, dict[str, Any]] = {}
    for gram in ngrams(tokens, max_n=6):
        hits = cache["by_name"].get(gram) or cache["by_name"].get(normalize_phrase(gram), [])
        if not hits:
            # British/American spelling already normalized; try exact_term for the gram.
            hits = [
                {
                    "term_code": item["code"],
                    "term_name": item["term"],
                    "term_level": item["level"],
                    "current_flag": item["current_flag"],
                    "pt_code": item.get("pt_code"),
                    "name_lower": item["term"].lower(),
                }
                for item in exact_term(gram, release_id)
            ]
        for hit in hits:
            key = normalize_phrase(hit["term_name"])
            current = found.get(key)
            if current is None or (hit["term_level"] == "LLT" and current.get("level") != "LLT"):
                found[key] = {
                    "text": hit["term_name"],
                    "normalized": gram,
                    "code": hit["term_code"],
                    "level": hit["term_level"],
                    "source": "terminology_match",
                }
    llm_concepts = extract_concepts_llm(narrative)
    known = set(found)
    for concept in llm_concepts:
        key = normalize_phrase(concept)
        if key in known:
            continue
        # Keep an LLM phrase only when it adds a concept not already grounded
        # in an official term, e.g. skip "severe headache" after Headache matched.
        if any(term in key.split() or term == key for term in known):
            continue
        if any(key in term or term in key for term in known):
            continue
        found[key] = {
            "text": concept,
            "normalized": key,
            "code": None,
            "level": None,
            "source": "llm_extraction",
        }
        known.add(key)
    if not found and narrative.strip():
        found["narrative"] = {
            "text": narrative.strip(),
            "normalized": normalize_phrase(narrative),
            "code": None,
            "level": None,
            "source": "narrative",
        }
    return list(found.values())


def identify_intent(narrative: str) -> str:
    text = narrative.lower()
    if any(word in text for word in ("adverse", "after taking", "after dose", "after the second dose", "drug", "vaccine")):
        return "adverse_event"
    if any(word in text for word in ("diagnosed", "diagnosis", "history of")):
        return "diagnosis"
    if len(content_tokens(narrative)) <= 6:
        return "single_phrase"
    return "clinical_finding"


def _unsupported_specificity(concept: str, candidate: dict[str, Any]) -> str | None:
    concept_norm = normalize_phrase(concept)
    term_norm = normalize_phrase(candidate["term"])
    if concept_norm == term_norm:
        return None
    concept_tokens = set(content_tokens(concept))
    term_tokens = set(content_tokens(candidate["term"]))
    extra = term_tokens - concept_tokens
    if extra and candidate["match_method"] not in {"exact_term", "exact_code"}:
        return (
            "Candidate is more specific than the source phrase; "
            f"unsupported modifiers: {', '.join(sorted(extra))}"
        )
    return None


def rank_candidates(concept: str, release_id: int, limit: int = 8) -> list[dict[str, Any]]:
    hits = hybrid_search(concept, release_id, levels=["LLT", "PT"], limit=20)
    if not any(item["match_method"] in {"exact_term", "exact_code", "lexical"} for item in hits):
        cache = _release_cache(release_id)
        for gram in ngrams(content_tokens(concept), max_n=6):
            if cache["by_name"].get(gram):
                hits.extend(hybrid_search(gram, release_id, levels=["LLT", "PT"], limit=8))
                break
    ranked = []
    seen = set()
    for item in hits:
        key = (item["code"], item["level"])
        if key in seen:
            continue
        seen.add(key)
        warning = _unsupported_specificity(concept, item)
        score = item["score"]
        if item["match_method"] == "exact_term":
            score += 1.5
        if item["level"] == "LLT" and item["match_method"] == "exact_term":
            score += 0.3
        if warning:
            score -= 0.8
        if item["current_flag"] != "Y":
            score -= 0.4
        ranked.append({**item, "score": round(score, 4), "warning": warning})
    ranked.sort(key=lambda row: row["score"], reverse=True)
    # MedDRA coding assigns the current LLT when the same exact term exists as a PT.
    for item in list(ranked):
        if item["level"] != "LLT" or item["current_flag"] != "Y":
            continue
        if item["match_method"] not in {"exact_term", "exact_code"}:
            continue
        for other in ranked:
            if (
                other["level"] == "PT"
                and other["code"] == item["code"]
                and other["match_method"] == item["match_method"]
                and other["score"] >= item["score"]
            ):
                item["score"] = round(other["score"] + 0.0001, 4)
    ranked.sort(key=lambda row: row["score"], reverse=True)
    return ranked[:limit]


def validate_code(code: str, release_id: int, narrative: str | None = None) -> dict[str, Any]:
    term = lookup_term(code, release_id)
    if not term:
        return {"valid": False, "reason": "Code does not exist in the selected MedDRA release"}
    try:
        hierarchy = hierarchy_for_code(code, release_id)
    except LookupError:
        return {"valid": False, "reason": "Hierarchy could not be resolved from the terminology database"}
    if not hierarchy.get("paths"):
        return {"valid": False, "reason": "No official hierarchy path exists for this code"}
    warnings = []
    if term["current_flag"] != "Y":
        warnings.append("Term is non-current in this MedDRA release")
    if narrative:
        warning = _unsupported_specificity(narrative, {"term": term["term_name"], "match_method": "validated"})
        if warning and normalize_phrase(narrative) != normalize_phrase(term["term_name"]):
            # Only warn when the narrative itself is the coding phrase.
            if len(content_tokens(narrative)) <= 8:
                warnings.append(warning)
    return {
        "valid": True,
        "term": term,
        "hierarchy": hierarchy,
        "warnings": warnings,
    }


def analyze_narrative(
    narrative: str,
    user_id: int | None,
    version: str | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    release = active_release(version)
    release_id = int(release["id"])
    concepts = extract_concepts(narrative, release_id)
    intent = identify_intent(narrative)
    session_id = uuid.uuid4().hex
    now = _now()
    db.execute(
        """
        INSERT INTO coding_sessions(id, user_id, release_id, narrative, intent, status, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (session_id, user_id, release_id, narrative, intent, "suggested", now, now),
    )

    concept_results = []
    for concept in concepts:
        query = concept["text"]
        ranked = rank_candidates(query, release_id, limit=limit)
        validated = []
        for rank, item in enumerate(ranked, start=1):
            check = validate_code(item["code"], release_id)
            if not check["valid"]:
                continue
            candidate_id = uuid.uuid4().hex
            rationale = (
                f"Retrieved by {', '.join(item.get('methods') or [item['match_method']])} "
                f"against official term '{item['term']}'."
            )
            warnings = []
            if item.get("warning"):
                warnings.append(item["warning"])
            warnings.extend(check.get("warnings") or [])
            db.execute(
                """
                INSERT INTO coding_candidates(
                    id, session_id, concept_text, term_code, term_name, term_level,
                    match_method, score, rank, hierarchy_json, rationale, warnings_json, review_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'suggested')
                """,
                (
                    candidate_id,
                    session_id,
                    concept["text"],
                    item["code"],
                    item["term"],
                    item["level"],
                    item["match_method"],
                    item["score"],
                    rank,
                    json.dumps(item["hierarchy"]),
                    rationale,
                    json.dumps(warnings),
                ),
            )
            validated.append(
                {
                    "candidate_id": candidate_id,
                    "code": item["code"],
                    "term": item["term"],
                    "level": item["level"],
                    "match_method": item["match_method"],
                    "methods": item.get("methods") or [item["match_method"]],
                    "score": item["score"],
                    "rank": rank,
                    "current_flag": item["current_flag"],
                    "hierarchy": item["hierarchy"],
                    "rationale": rationale,
                    "warnings": warnings,
                    "review_status": "suggested",
                    "alternatives": [],
                }
            )
        if validated:
            primary = validated[0]
            primary["alternatives"] = validated[1:]
            concept_results.append(
                {
                    "concept": concept,
                    "suggested": primary,
                    "candidates": validated,
                    "missing_information": _missing_information(concept["text"], primary),
                }
            )
        else:
            concept_results.append(
                {
                    "concept": concept,
                    "suggested": None,
                    "candidates": [],
                    "missing_information": "No validated MedDRA candidate was retrieved for this concept.",
                }
            )

    llm_note = None
    flat = [item["suggested"] for item in concept_results if item.get("suggested")]
    if flat:
        llm_note = explain_candidates(narrative, flat)

    return {
        "session_id": session_id,
        "release": {"id": release_id, "version": release["version"], "language": release["language"]},
        "intent": intent,
        "status": "suggested",
        "concepts": concepts,
        "results": concept_results,
        "llm_note": llm_note,
        "disclaimer": "Suggested codes are not approved until a medical coder completes human review.",
    }


def _missing_information(concept: str, candidate: dict[str, Any]) -> str | None:
    if candidate.get("warnings"):
        return "Additional clinical detail is required before a more specific term can be supported."
    if candidate["match_method"] not in {"exact_term", "exact_code"} and candidate["score"] < 1.0:
        return "The narrative does not uniquely support a single official term; review alternatives."
    return None


def get_session(session_id: str) -> dict[str, Any] | None:
    session = db.query_one("SELECT * FROM coding_sessions WHERE id = ?", (session_id,))
    if not session:
        return None
    candidates = db.query(
        "SELECT * FROM coding_candidates WHERE session_id = ? ORDER BY concept_text, rank",
        (session_id,),
    )
    decisions = db.query(
        "SELECT * FROM coding_decisions WHERE session_id = ? ORDER BY created_at",
        (session_id,),
    )
    return {
        "session": dict(session),
        "candidates": [dict(row) for row in candidates],
        "decisions": [dict(row) for row in decisions],
    }
