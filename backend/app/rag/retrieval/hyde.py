"""
HyDE — Hypothetical Document Embeddings (optional dense-retrieval aid).

Generates a short passage that *resembles* a corpus excerpt for the user
question, embeds it in **document** space, and returns that vector for Chroma
nearest-neighbor search.

Critical safety rules
---------------------
- The hypothetical text is NEVER returned as a retrieval hit.
- It must NEVER enter LLM context, sources, or citations.
- Callers use it only as an embedding input for dense search.
- BM25 and reranking continue to use the original user question.
"""
from __future__ import annotations

import logging
from typing import List, Optional

from app.config import get_settings

logger = logging.getLogger(__name__)

_HYDE_SYSTEM = (
    "You write short hypothetical document passages for retrieval. "
    "Given a user question, invent a concise excerpt that could appear in a "
    "technical PDF answering that question. Write as document prose, not as "
    "an assistant reply. Do not mention that the text is hypothetical. "
    "Do not add disclaimers. Output plain text only."
)


def hyde_enabled() -> bool:
    return bool(getattr(get_settings(), "HYDE_ENABLED", False))


def generate_hypothetical_document(question: str) -> str:
    """Ask the chat LLM for a short hypothetical corpus passage.

    Returns empty string on failure so callers can fall back to query embedding.
    """
    text = (question or "").strip()
    if not text:
        return ""

    settings = get_settings()
    max_tokens = int(getattr(settings, "HYDE_MAX_TOKENS", 256) or 256)
    temperature = float(getattr(settings, "HYDE_TEMPERATURE", 0.3) or 0.3)

    try:
        from app.rag.llm.agent import get_llm_client, llm_model_for_provider

        client = get_llm_client()
        model = llm_model_for_provider()
    except Exception as exc:
        logger.warning("HyDE skipped (LLM client unavailable): %s", exc)
        return ""

    try:
        response = client.chat_completion(
            messages=[
                {"role": "system", "content": _HYDE_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        "Write one short hypothetical document excerpt (3–8 sentences) "
                        "that would answer this question if it appeared in a PDF:\n\n"
                        f"{text}"
                    ),
                },
            ],
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    except Exception as exc:
        logger.warning("HyDE generation failed: %s", exc)
        return ""

    if not response or not getattr(response, "choices", None):
        return ""
    content = (response.choices[0].message.content or "").strip()
    # Strip accidental markdown fences / role chatter.
    if content.startswith("```"):
        parts = content.split("```")
        content = parts[1] if len(parts) > 1 else content
        if content.lstrip().startswith("text"):
            content = content.lstrip()[4:]
    content = content.strip().strip('"').strip()
    if len(content) < 20:
        logger.info("HyDE output too short — ignoring")
        return ""
    # Hard cap so embed path stays cheap.
    return content[:4000]


def embed_hypothetical_document(hypo_text: str) -> Optional[List[float]]:
    """Embed a HyDE passage in document space (matches indexed chunk vectors).

    Uses ``embed_documents`` so nomic applies ``search_document:`` rather than
    ``search_query:``. Returns None on empty input or embed failure.
    """
    text = (hypo_text or "").strip()
    if not text:
        return None
    try:
        from app.rag.embeddings.embeddings import embed_texts

        vectors = embed_texts([text])
        if not vectors or not vectors[0]:
            return None
        return vectors[0]
    except Exception as exc:
        logger.warning("HyDE document embedding failed: %s", exc)
        return None


def dense_embedding_for_query(
    question: str,
    *,
    force: bool = False,
) -> tuple[List[float], Optional[str]]:
    """
    Resolve the dense-search embedding for one retrieve call.

    Returns ``(embedding, hypo_text_or_none)``.
    When HyDE is disabled or fails, falls back to ``embed_query(question)``.
    Pass ``force=True`` for low-confidence fallbacks that temporarily enable
    HyDE without flipping ``HYDE_ENABLED`` for every query.
    ``hypo_text`` is for debug/telemetry only — never pass it to the answer LLM.
    """
    from app.rag.embeddings.embeddings import embed_query

    if not force and not hyde_enabled():
        return embed_query(question), None

    hypo = generate_hypothetical_document(question)
    if not hypo:
        logger.info("HyDE fallback → embed_query (no hypothetical text)")
        return embed_query(question), None

    vector = embed_hypothetical_document(hypo)
    if vector is None:
        logger.info("HyDE fallback → embed_query (embed failed)")
        return embed_query(question), None

    logger.info("HyDE dense embedding ready (hypo_chars=%d)", len(hypo))
    return vector, hypo
