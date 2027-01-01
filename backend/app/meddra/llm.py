"""Bedrock Nova LLM over IAM. Used only on retrieved, validated terminology."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any

import httpx
from botocore.exceptions import BotoCoreError, ClientError

from app.meddra.aws_iam import bedrock_interactive_client, iam_status, load_iam_environment
from app.meddra.config import get_settings
from app.meddra.logging_setup import request_id_var
from app.meddra.mapping_runtime import Control, MappingError, control, current_control, with_retries

logger = logging.getLogger(__name__)


def resolve_llm() -> str:
    settings = get_settings()
    requested = (settings.LLM_PROVIDER or "bedrock").lower()
    if requested in {"none", "off"}:
        return "none"
    if requested != "auto":
        return requested
    load_iam_environment()
    status = iam_status()
    if status["iam_configured"] or status["credential_source"] == "default_chain":
        return "bedrock"
    try:
        response = httpx.get(f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=1.5)
        if response.status_code == 200:
            return "ollama"
    except Exception:
        pass
    return "none"


def complete(prompt: str, max_tokens: int = 800) -> str | None:
    provider = resolve_llm()
    if provider == "none":
        return None
    try:
        if provider == "ollama":
            return _ollama(prompt)
        if provider == "bedrock":
            return _bedrock(prompt, max_tokens)
    except Exception as exc:
        logger.warning("LLM call failed: %s", exc)
        return None
    return None


def _ollama(prompt: str) -> str:
    settings = get_settings()
    response = httpx.post(
        f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/chat",
        json={
            "model": settings.LLM_MODEL,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


def _bedrock(prompt: str, max_tokens: int) -> str:
    settings = get_settings()
    def invoke() -> str:
        client = interactive_client("llm")
        response = client.converse(
            modelId=settings.BEDROCK_MODEL_ID,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": 0},
        )
        if response.get("stopReason") == "max_tokens":
            raise MappingError("The model response was truncated.", "invalid_response")
        blocks = response["output"]["message"]["content"]
        text = "".join(block["text"] for block in blocks if isinstance(block.get("text"), str))
        if not text.strip():
            raise MappingError("The model returned an empty response.", "invalid_response")
        return text

    token = current_control.set(Control(
        request_id_var.get(),
        (settings.MAPPING_LLM_TIMEOUT_SECONDS + settings.MAPPING_RETRY_DELAY_SECONDS * 4)
        * (settings.MAPPING_MAX_RETRIES + 1),
    ))
    try:
        return with_retries(invoke, settings.MAPPING_LLM_TIMEOUT_SECONDS, "Language model")
    except (ClientError, BotoCoreError) as exc:
        raise RuntimeError(f"Bedrock Nova call failed: {exc.__class__.__name__}") from exc
    finally:
        current_control.reset(token)


def extract_concepts_llm(narrative: str) -> list[str]:
    prompt = (
        "Extract medical concepts from this clinical narrative. "
        "Return JSON only: {\"concepts\": [\"...\"]}. "
        "Include symptoms, diagnoses, findings, and adverse events. "
        "Do not invent MedDRA codes. Do not add diagnoses that are not stated.\n\n"
        f"Narrative:\n{narrative[:4000]}"
    )
    provider = resolve_llm()
    if provider == "none":
        return []
    raw = complete(prompt)
    if not raw:
        raise MappingError(
            "Adverse event extraction failed because the language model did not respond. Retry the request.",
            "extraction_failed", True,
        )
    try:
        start = raw.find("{")
        end = raw.rfind("}")
        payload = json.loads(raw[start : end + 1])
        concepts = payload["concepts"]
        if not isinstance(concepts, list) or any(not isinstance(item, str) for item in concepts):
            raise ValueError("Invalid concepts")
        return [item.strip() for item in concepts if item.strip()]
    except Exception as exc:
        raise MappingError(
            "Adverse event extraction failed because the language model returned an invalid response.",
            "invalid_response",
        ) from exc


def explain_candidates(narrative: str, candidates: list[dict[str, Any]]) -> str | None:
    slim = [
        {
            "code": item["code"],
            "term": item["term"],
            "level": item["level"],
            "method": item["match_method"],
        }
        for item in candidates[:8]
    ]
    prompt = (
        "You are assisting a medical coder. Use ONLY the retrieved terminology records. "
        "Do not invent codes. Do not choose a more specific diagnosis than the narrative supports. "
        "Return a short rationale.\n\n"
        f"Narrative:\n{narrative[:3000]}\n\nRetrieved records:\n{json.dumps(slim)}"
    )
    return complete(prompt, max_tokens=400)


_client_lock = threading.Lock()


def interactive_client(kind: str = "llm"):
    with _client_lock:
        return bedrock_interactive_client(kind)


def mapping_model() -> str:
    settings = get_settings()
    if resolve_llm() == "ollama":
        return settings.MAPPING_LLM_MODEL or settings.LLM_MODEL
    return settings.MAPPING_LLM_MODEL or settings.BEDROCK_MODEL_ID


def parse_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        value = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise MappingError("The model returned malformed JSON. Retry the mapping.", "invalid_response") from exc
    if not isinstance(value, dict):
        raise MappingError("The model returned an invalid structured response.", "invalid_response")
    return value


def complete_json(prompt: str, max_tokens: int = 1200, purpose: str = "mapping") -> dict[str, Any]:
    """Strict structured completion for the interactive mapping pipeline."""
    ctl = control()
    settings = get_settings()
    provider = resolve_llm()
    if provider == "none":
        raise MappingError("The language model is disabled. Enable it to process this input.", "llm_disabled")
    if provider not in {"bedrock", "ollama"}:
        raise MappingError(f"Unsupported language model provider: {provider}.", "configuration_error")
    model = mapping_model()

    def invoke() -> str:
        if provider == "ollama":
            response = httpx.post(
                f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0, "num_predict": max_tokens},
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=httpx.Timeout(
                    settings.MAPPING_LLM_TIMEOUT_SECONDS,
                    connect=settings.MAPPING_CONNECT_TIMEOUT_SECONDS,
                ),
                headers={"X-Request-ID": ctl.trace_id},
            )
            response.raise_for_status()
            body = response.json()
            if body.get("done_reason") == "length":
                raise MappingError("The model response was truncated. Submit a smaller input.", "invalid_response")
            return body["message"]["content"]

        response = interactive_client("llm").converse(
            modelId=model,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": 0},
        )
        if response.get("stopReason") == "max_tokens":
            raise MappingError("The model response was truncated. Submit a smaller input.", "invalid_response")
        if response.get("stopReason") not in {None, "end_turn", "stop_sequence"}:
            raise MappingError(
                f"The model did not complete its response ({response.get('stopReason')}).",
                "invalid_response",
            )
        blocks = response.get("output", {}).get("message", {}).get("content", [])
        ctl.record(
            "llm_usage",
            purpose=purpose,
            model=model,
            usage=response.get("usage", {}),
            provider_request_id=response.get("ResponseMetadata", {}).get("RequestId"),
        )
        return "".join(block["text"] for block in blocks if isinstance(block.get("text"), str))

    started = time.monotonic()
    attempts = 0

    def tracked_invoke() -> str:
        nonlocal attempts
        attempts += 1
        return invoke()

    raw = None
    failure = None
    try:
        raw = with_retries(tracked_invoke, settings.MAPPING_LLM_TIMEOUT_SECONDS, f"Language model ({purpose})")
        if not isinstance(raw, str) or not raw.strip():
            raise MappingError("The model returned an empty response. Retry the mapping.", "invalid_response")
        return parse_json_object(raw)
    except BaseException as exc:
        failure = str(exc) if isinstance(exc, MappingError) else "The language model call failed."
        raise
    finally:
        ctl.record(
            "llm_exchange",
            purpose=purpose,
            provider=provider,
            model=model,
            status="failed" if failure else "completed",
            error=failure,
            attempts=attempts,
            request_chars=len(prompt),
            response_chars=len(raw) if isinstance(raw, str) else 0,
            duration_ms=round((time.monotonic() - started) * 1000),
            prompt=prompt,
            response=raw,
        )
