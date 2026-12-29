"""
Agentic RAG — answer generation on top of hybrid retrieval.

LLM backends (verified defaults in config.py):
- ollama (default): LLM_MODEL=qwen2.5:3b, LLM_TEMPERATURE=0.3, LLM_MAX_NEW_TOKENS=1024
- huggingface: ReAct agent with PDFSearchTool / MathTool / WebSearchTool

Default ask path when ``settings.uses_ollama_llm`` is True:
  generate_answer / generate_answer_stream
    → _generate_answer_direct / _generate_answer_stream_direct
    → retrieve(...) → _format_context → SYSTEM_PROMPT + RAG_PROMPT_TEMPLATE
    → OllamaChatClient.chat_completion(model=qwen2.5:3b)

Common example question (all six files):
  "According to the schedule table, what value applies for the
   stated parameters?"
"""
import logging
import json
import re
import time
from contextlib import contextmanager
from typing import List, Dict, Any, Optional, Generator, Tuple, Iterator, Sequence

from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate

from app.config import get_settings
from app.rag.retrieval.retriever import retrieve
from app.rag.prompts.prompts import (
    AGENT_SYSTEM_PROMPT,
    GREETING_PROMPT,
    MULTI_DOC_COMPARISON_GUIDANCE,
    RAG_PROMPT_TEMPLATE,
    SYSTEM_PROMPT,
)


@contextmanager
def _ai_trace_step(name: str, *, input_summary: Any = None) -> Iterator[Any]:
    """Best-effort stage recorder; setup/teardown failures never break the RAG path.

    Must not yield again after a body exception — that raises
    ``RuntimeError: generator didn't stop after throw()``.
    """
    step = None
    try:
        from app.services.ai_tracing import begin_step

        step = begin_step(name, input_summary=input_summary)
    except Exception:
        step = None

    try:
        yield step
    except Exception as exc:
        if step is not None:
            try:
                from app.services.ai_tracing import end_step

                end_step(step, error=exc)
            except Exception:
                pass
        raise
    else:
        if step is not None:
            try:
                from app.services.ai_tracing import end_step

                if getattr(step, "status", None) == "running":
                    end_step(step, status="success")
                else:
                    end_step(step, status=getattr(step, "status", None) or "success")
            except Exception:
                pass


def _resolve_runtime_prompts(
    *,
    question: str,
    user_id: str,
    session_id: Optional[str] = None,
    document_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
    chat_history: Optional[List[Dict[str, Any]]] = None,
    retrieved_context: Optional[str] = None,
    llm_provider: Optional[str] = None,
    prompt_type: str = "rag",
):
    """Assemble Global Base + Domain Overlay + Task prompt from DB.

    Falls back to hardcoded ``prompts.py`` constants if resolution fails.
    """
    from app.database import SessionLocal
    from app.services.prompt_management.resolver import (
        ResolvedPrompts,
        infer_task_type,
        resolve_prompts,
    )

    attach_ids = _unique_document_ids(document_ids)
    if document_id and document_id not in attach_ids:
        attach_ids = [document_id, *attach_ids]
    task = prompt_type if prompt_type != "rag" else infer_task_type(question, "rag")
    db = SessionLocal()
    try:
        resolved = resolve_prompts(
            db,
            question=question,
            prompt_type=task,
            user_id=user_id,
            session_id=session_id,
            document_ids=attach_ids,
            retrieved_context=retrieved_context,
            chat_history=chat_history,
            llm_provider=llm_provider,
            persist_execution=True,
        )
        db.commit()
        return resolved
    except Exception as exc:
        logger.warning("Dynamic prompt resolution failed; using static prompts: %s", exc)
        db.rollback()
        return ResolvedPrompts(
            domain="general",
            confidence=0.0,
            was_fallback=True,
            system_prompt=SYSTEM_PROMPT,
            task_prompt=(
                GREETING_PROMPT
                if task == "greeting"
                else AGENT_SYSTEM_PROMPT
                if task == "agent"
                else RAG_PROMPT_TEMPLATE
            ),
            prompt_type=task,
            rationale=f"static fallback: {exc}",
        )
    finally:
        db.close()
from app.exceptions import ExternalServiceException
from app.rag.utils.security import MALFORMED_OUTPUT_MESSAGE, OutputParserError, parse_agent_output
from app.rag.utils.tools import PDFSearchTool, MathTool, WebSearchTool
from app.rag.utils.tracing import trace_function
from app.rag.utils.keywords import extract_keywords

logger = logging.getLogger(__name__)
settings = get_settings()


def persist_document_keywords(document, chunks, db) -> None:
    """
    What: Compute TF-IDF keywords for a document and save them on the DB row.
    Why:  UI / search hints can show key terms without re-scanning all chunks.
    How:  ``extract_keywords`` on chunk texts → ``document.keywords`` JSON string.
    In:   SQLAlchemy document, list of chunk dicts, db session
    Out:  None (mutates document and stages it with ``db.add``)

    Connects to: indexing pipeline after chunks exist (not the ask path).
    Never overwrites existing keywords with an empty extraction result.
    """
    raw_texts: List[str] = []
    for chunk in chunks or []:
        if isinstance(chunk, dict):
            text = (chunk.get("text") or chunk.get("content") or "").strip()
        elif isinstance(chunk, str):
            text = chunk.strip()
        else:
            continue
        if text:
            raw_texts.append(text)

    if not raw_texts:
        logger.info(
            "Skipping keyword persist for document %s — no usable chunk text",
            getattr(document, "id", None),
        )
        return

    kws = extract_keywords(raw_texts, top_n=10)
    if not kws:
        logger.info(
            "Skipping keyword persist for document %s — empty extraction",
            getattr(document, "id", None),
        )
        return

    document.keywords = json.dumps(kws)
    db.add(document)


def normalize_llm_provider(provider: Optional[str] = None) -> str:
    """Resolve per-request or configured LLM provider to a canonical id.

    Production never selects Ollama — requests are coerced to Bedrock.
    """
    chosen = (provider or settings.LLM_PROVIDER or "ollama").strip().lower()
    aliases = {
        "bedrock_nova": "bedrock",
        "nova": "bedrock",
        "nova2": "bedrock",
        "nova_2_lite": "bedrock",
        "qwen": "ollama",
    }
    chosen = aliases.get(chosen, chosen)
    if settings.is_production and chosen == "ollama":
        logger.warning(
            "Ollama LLM requested in production; using Bedrock Nova instead"
        )
        return "bedrock"
    return chosen


def llm_model_for_provider(provider: Optional[str] = None) -> str:
    """Model id passed to chat_completion for the selected provider."""
    chosen = normalize_llm_provider(provider)
    if chosen == "bedrock":
        return settings.BEDROCK_MODEL_ID
    return settings.LLM_MODEL


def get_llm_client(llm_provider: Optional[str] = None):
    """Return InferenceClient-compatible chat client for the active LLM provider.

    Exact default branch
    --------------------
    settings.uses_ollama_llm True:
      check_ollama_reachable("http://localhost:11434")
      check_ollama_model(..., "qwen2.5:3b")
      return OllamaChatClient(base_url=..., model="qwen2.5:3b")

    Bedrock (LLM_PROVIDER=bedrock or llm_provider=bedrock):
      return BedrockNovaChatClient(model_id=us.amazon.nova-2-lite-v1:0)

    Exact call site in direct RAG
    -----------------------------
    client.chat_completion(
      messages=[{"role":"system","content": SYSTEM_PROMPT},
                {"role":"user","content": user_prompt}],
      model=settings.LLM_MODEL,          # "qwen2.5:3b"
      max_tokens=settings.LLM_MAX_NEW_TOKENS,  # 1024
      temperature=settings.LLM_TEMPERATURE,    # 0.3
      stream=False|True,
    )

    Also used by: retriever._generate_query_variants (rewrite).
    """
    provider = normalize_llm_provider(llm_provider)

    if provider == "bedrock":
        from app.rag.llm.bedrock_client import BedrockNovaChatClient

        return BedrockNovaChatClient(
            model_id=settings.BEDROCK_MODEL_ID,
            region=settings.BEDROCK_REGION,
        )

    if provider == "ollama" or (provider != "huggingface" and settings.uses_ollama_llm):
        from app.rag.llm.ollama_client import (
            OllamaChatClient,
            check_ollama_model,
            check_ollama_reachable,
        )

        ollama_model = llm_model_for_provider("ollama")
        check_ollama_reachable(settings.OLLAMA_BASE_URL)
        check_ollama_model(settings.OLLAMA_BASE_URL, ollama_model)
        return OllamaChatClient(
            base_url=settings.OLLAMA_BASE_URL,
            model=ollama_model,
        )

    try:
        from huggingface_hub import InferenceClient
    except ImportError as exc:
        raise RuntimeError(
            "LLM_PROVIDER=huggingface requires huggingface-hub. "
            "Install with: pip install -r backend/requirements-dev.txt "
            "(production uses LLM_PROVIDER=bedrock)."
        ) from exc

    return InferenceClient()


def _format_chat_history(
    messages: List[Dict[str, str]],
    *,
    max_turns: int = 24,
    max_chars: int = 1200,
) -> str:
    """Serialize prior turns for the prompt via DB-backed conversation memory helpers.

    Exact example
    -------------
    IN:  []  →  OUT: ""
    IN:  [{"role":"user","content":"What about asthma?"},
          {"role":"assistant","content":"Indicated for ages 6+."}]
    OUT includes a Previous conversation header with User/Assistant lines.

    For the first question in a new session, history is empty → "".
    When compaction has run, ``messages`` may start with a conversation-memory
    block followed by recent verbatim turns.
    """
    if not messages:
        return ""
    from app.config import get_settings
    from app.services.conversation_memory import build_prompt_history

    settings = get_settings()
    recent = int(
        getattr(settings, "CONTEXT_RECENT_MESSAGES", None) or max_turns or 24
    )
    return build_prompt_history(
        messages,
        recent_limit=max(4, min(recent, max_turns)),
        max_chars_per_msg=max_chars,
    )


def _history_for_rag_prompt(
    question: str,
    chat_history: Optional[List[Dict[str, str]]],
    *,
    has_attach: bool,
) -> str:
    """Format prior turns only when they should influence this grounded ask."""
    if not chat_history:
        return ""
    from app.services.conversation_memory import should_inject_prompt_history

    if not should_inject_prompt_history(question, has_attach=has_attach):
        return ""
    return _format_chat_history(chat_history)


def _build_chat_llm():
    """
    What: Build a LangChain chat model for the ReAct agent (HF path).
    Why:  ``create_react_agent`` needs a LangChain-compatible LLM, not raw HTTP.
    How:  Ollama → ``build_chat_ollama``; HF → ``ChatHuggingFace`` over Endpoint.
    Out:  LangChain chat model

    Connects to: ``get_agent_executor`` only (not used on Ollama direct RAG path).
    """
    if settings.uses_ollama_llm:
        from app.rag.llm.ollama_client import (
            build_chat_ollama,
            check_ollama_model,
            check_ollama_reachable,
        )

        check_ollama_reachable(settings.OLLAMA_BASE_URL)
        check_ollama_model(settings.OLLAMA_BASE_URL, settings.LLM_MODEL)
        return build_chat_ollama(
            base_url=settings.OLLAMA_BASE_URL,
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.LLM_MAX_NEW_TOKENS,
        )

    try:
        from langchain_huggingface import HuggingFaceEndpoint
        from langchain_huggingface.chat_models import ChatHuggingFace
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace LangChain packages are not installed. "
            "Install with: pip install -r backend/requirements-dev.txt "
            "(production uses Bedrock / Ollama direct RAG)."
        ) from exc

    llm = HuggingFaceEndpoint(
        repo_id=settings.LLM_MODEL,
        max_new_tokens=settings.LLM_MAX_NEW_TOKENS,
        temperature=settings.LLM_TEMPERATURE,
        timeout=300,
    )
    return ChatHuggingFace(llm=llm)


def get_agent_executor(
    user_id: str,
    document_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
    top_k: Optional[int] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    question: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    authorized_document_ids: Optional[List[str]] = None,
):
    """
    What: Wire PDF / math / web tools into a LangChain ReAct ``AgentExecutor``.
    Why:  On HuggingFace, the model decides when to call ``pdf_search`` etc.
    How:  Create tools → chat LLM → ReAct prompt (+ multi-doc guidance) → executor.
    In:   user/document scope, optional history
    Out:  ``(executor, pdf_tool, formatted_history)``
          ``pdf_tool.last_sources`` later becomes citation chips

    Connects to: ``generate_answer`` / ``generate_answer_stream`` HF branches.
    """

    # Initialize tools
    pdf_tool = PDFSearchTool(
        user_id=user_id,
        document_id=document_id,
        document_ids=document_ids,
        top_k=top_k,
        filters=filters,
        authorized_document_ids=authorized_document_ids,
    )
    tools = [pdf_tool, MathTool(), WebSearchTool()]

    chat_llm = _build_chat_llm()

    # Setup Agent — prefer DB agent template + domain overlay
    try:
        resolved = _resolve_runtime_prompts(
            question=question or "agent_setup",
            user_id=user_id,
            document_id=document_id,
            document_ids=document_ids,
            chat_history=chat_history,
            prompt_type="agent",
        )
        agent_prompt_text = resolved.task_prompt or AGENT_SYSTEM_PROMPT
        for block in (resolved.system_prompt or "").split("\n\n"):
            if block.strip().startswith("DOMAIN FOCUS"):
                agent_prompt_text = agent_prompt_text.replace(
                    "Begin!",
                    block.strip() + "\n\nBegin!",
                    1,
                )
                break
    except Exception:
        agent_prompt_text = AGENT_SYSTEM_PROMPT
    if document_ids and len(document_ids) > 1:
        agent_prompt_text = agent_prompt_text.replace(
            "Begin!",
            MULTI_DOC_COMPARISON_GUIDANCE + "\nBegin!",
            1,
        )
    prompt = PromptTemplate.from_template(agent_prompt_text)
    agent = create_react_agent(chat_llm, tools, prompt)

    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5,
    )

    has_attach = bool(document_id or _unique_document_ids(document_ids))
    formatted_history = _history_for_rag_prompt(
        question or "",
        chat_history,
        has_attach=has_attach,
    )

    return executor, pdf_tool, formatted_history

def is_greeting(question: str) -> bool:
    """True iff normalized question is in the fixed greetings set."""
    from app.services.conversation_memory import is_greeting as _is_greeting

    return _is_greeting(question)


def is_capability_question(question: str) -> bool:
    """True for product/capability questions that must not drift into document RAG."""
    from app.services.conversation_memory import (
        is_capability_question as _is_capability,
    )

    return _is_capability(question)


def is_chat_memory_question(question: str) -> bool:
    """True when the user asks to answer from chat memory / this session only."""
    from app.services.conversation_memory import (
        is_chat_memory_question as _is_memory,
    )

    return _is_memory(question)


def _maybe_quiz_intent(question: str, document_id: Optional[str], document_ids: Optional[List[str]]):
    """Return QuizIntent when the user asks for an interactive quiz."""
    from app.rag.utils.quiz import parse_quiz_intent

    return parse_quiz_intent(
        question,
        has_document=bool(document_id or document_ids),
    )


def _unique_document_ids(document_ids: Optional[List[str]]) -> List[str]:
    """Preserve order while dropping empty / duplicate IDs."""
    unique: List[str] = []
    seen = set()
    for raw in document_ids or []:
        doc_id = str(raw) if raw is not None else ""
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            unique.append(doc_id)
    return unique


def _is_summarize_attached_intent(question: str) -> bool:
    """True for summarize / list / what-are-these-docs style questions."""
    q = (question or "").lower().strip()
    if not q:
        return False
    markers = (
        "summarize",
        "summarise",
        "summary",
        "overview of",
        "what are these",
        "what are the documents",
        "what documents",
        "list the documents",
        "list attached",
        "list the attached",
        "documents attached",
        "all attached",
        "all the attached",
        "tell me about these",
        "tell me about the documents",
        "what's attached",
        "whats attached",
        "which documents",
        "attached pdfs",
        "attached documents",
    )
    return any(marker in q for marker in markers)


def _load_attached_document_rows(user_id: str, document_ids: List[str]) -> List[Dict[str, Any]]:
    """Load filename + stored summary for each attached document ID."""
    if not document_ids:
        return []
    try:
        from app.database import SessionLocal
        from app.models import Document

        db = SessionLocal()
        try:
            rows = (
                db.query(Document)
                .filter(Document.user_id == user_id, Document.id.in_(document_ids))
                .all()
            )
            by_id = {str(row.id): row for row in rows}
            out: List[Dict[str, Any]] = []
            for doc_id in document_ids:
                row = by_id.get(doc_id)
                if not row:
                    continue
                out.append(
                    {
                        "id": doc_id,
                        "filename": row.original_name or "document",
                        "summary": (row.summary or "").strip(),
                    }
                )
            return out
        finally:
            db.close()
    except Exception as exc:
        logger.warning("Failed loading attached document summaries: %s", exc)
        return []


def _build_attached_summarize_context(
    question: str,
    user_id: str,
    document_ids: List[str],
) -> Optional[Tuple[str, List[Dict[str, Any]]]]:
    """Build per-doc summary context for summarize/list-attached intents.

    Returns ``(context, sources)`` or ``None`` when intent does not apply.
    Falls back to 1–2 retrieved chunks per doc when ``Document.summary`` is empty.
    """
    if len(document_ids) < 1 or not _is_summarize_attached_intent(question):
        return None

    docs = _load_attached_document_rows(user_id, document_ids)
    if not docs:
        return None

    parts: List[str] = []
    sources: List[Dict[str, Any]] = []
    for i, doc in enumerate(docs, start=1):
        filename = doc["filename"]
        summary = doc["summary"]
        if not summary:
            fallback = retrieve(
                query=question,
                user_id=user_id,
                document_id=doc["id"],
                document_ids=None,
                top_k=2,
            )
            if fallback:
                summary = "\n".join(
                    (c.get("text") or "").strip() for c in fallback if c.get("text")
                ).strip()
                for chunk in fallback:
                    sources.append(
                        {
                            "text": chunk["text"][:300]
                            + ("..." if len(chunk["text"]) > 300 else ""),
                            "filename": chunk.get("filename", filename),
                            "page": chunk.get("page", "?"),
                            "score": chunk.get("score", 0),
                            "confidence": chunk.get("confidence", 0),
                            "bbox": chunk.get("bbox", ""),
                            "chunk_type": _source_chunk_type(chunk),
                        }
                    )
            else:
                summary = "(No stored summary or retrievable chunks for this document.)"

        if not any(s.get("filename") == filename for s in sources):
            preview = summary[:300] + ("..." if len(summary) > 300 else "")
            sources.append(
                {
                    "text": preview,
                    "filename": filename,
                    # SourceChunk.page is int — use 0 for stored-summary citations.
                    "page": 0,
                    "score": 1.0,
                    "confidence": 100.0,
                    "bbox": "",
                    "chunk_type": "summary",
                }
            )

        parts.append(
            f"[{i}] Document: {filename}\n"
            f"Stored summary / excerpt:\n{summary}"
        )

    header = (
        "The user asked to summarize or list the attached documents. "
        "Produce a structured overview that covers EVERY document below by filename. "
        "Do not omit any document.\n\n"
    )
    return header + "\n\n".join(parts), sources


def _multi_doc_prompt_prefix(document_ids: Optional[List[str]], chunks: List[Dict[str, Any]]) -> str:
    """Light nudge so multi-attach answers cover each filename."""
    unique = _unique_document_ids(document_ids)
    if len(unique) <= 1:
        return ""
    names = []
    seen = set()
    for chunk in chunks:
        name = chunk.get("filename")
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    name_line = ", ".join(names) if names else f"{len(unique)} attached documents"
    return (
        MULTI_DOC_COMPARISON_GUIDANCE.strip()
        + f"\nCover each attached document ({name_line}) when the question is broad.\n\n"
    )


def _table_json_appendix(chunk: Dict[str, Any], *, max_rows: Optional[int] = None) -> str:
    """Compact structured table appendix so answer stage sees headers/rows, not text only.

    Prefers TableRAG-hydrated ``table_prompt_block`` (slim grid when enabled).
    """
    prompt_block = chunk.get("table_prompt_block")
    if isinstance(prompt_block, str) and prompt_block.strip():
        return prompt_block.strip()

    raw = chunk.get("table") or chunk.get("table_json")
    if not raw:
        return ""
    try:
        import json as _json

        table = _json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return ""
    if not isinstance(table, dict):
        return ""
    if max_rows is None:
        max_rows = int(getattr(settings, "TABLE_RAG_PROMPT_MAX_ROWS", 8) or 8)
    try:
        from app.rag.table_rag.representations import compact_table_prompt_block

        return compact_table_prompt_block(
            table,
            max_rows=max_rows,
            relevant_row_indices=chunk.get("relevant_row_indices"),
            relevant_col_indices=chunk.get("relevant_col_indices"),
            slim=bool(getattr(settings, "TABLE_RAG_PROMPT_SLIM", True)),
            include_understanding=False,
        )
    except Exception:
        pass
    headers = [str(h or "") for h in (table.get("headers") or [])]
    rows = [list(r) for r in (table.get("rows") or [])][:max_rows]
    if not headers and not rows:
        return ""
    lines = ["Structured table_json:"]
    if headers:
        lines.append("headers: " + " | ".join(headers))
    for idx, row in enumerate(rows):
        cells = [str(c or "") for c in row]
        lines.append(f"row[{idx}]: " + " | ".join(cells))
    if len(table.get("rows") or []) > max_rows:
        lines.append(f"... ({len(table['rows']) - max_rows} more rows)")
    if table.get("needs_verification") or table.get("low_confidence_cells"):
        lines.append(
            "WARNING: low-confidence table extraction; verify numeric values."
        )
    return "\n".join(lines)


def _answer_temperature(question: str) -> float:
    """Use greedy decoding for structured table lookups; else configured default."""
    try:
        from app.rag.table_rag.routing import route_query

        if route_query(question or "").wants_structured_lookup:
            return 0.0
    except Exception:
        pass
    try:
        return float(settings.LLM_TEMPERATURE)
    except Exception:
        return 0.3


def _format_context(chunks: List[Dict[str, Any]]) -> str:
    """Build the evidence block for ``RAG_PROMPT_TEMPLATE`` ``{context}``.

    Token controls:
    - Hydrated table chunks prefer ``table_prompt_block`` only (no duplicate text).
    - Deduplicate by ``table_id`` so card + row-window do not both expand.
    - Enforce ``RAG_CONTEXT_MAX_CHARS`` budget (drop lowest-priority tail).
    """
    skip_text = bool(
        getattr(settings, "TABLE_RAG_SKIP_CHUNK_TEXT_WHEN_HYDRATED", True)
    )
    max_chars = int(getattr(settings, "RAG_CONTEXT_MAX_CHARS", 28000) or 28000)
    parts: List[str] = []
    seen_table_ids: set = set()
    used = 0
    emitted = 0

    for chunk in chunks:
        filename = chunk.get("filename", "document")
        page = chunk.get("page", "?")
        text = chunk.get("text", "") or ""
        meta_bits = []
        section = (chunk.get("section") or "").strip()
        subsection = (chunk.get("subsection") or "").strip()
        chunk_type = (chunk.get("chunk_type") or chunk.get("content_type") or "").strip()
        if section:
            meta_bits.append(f"Section: {section}")
        if subsection:
            meta_bits.append(f"Subsection: {subsection}")
        if chunk_type:
            meta_bits.append(f"Type: {chunk_type}")

        table_id = str(chunk.get("table_id") or "").strip()
        appendix = _table_json_appendix(chunk)
        is_tableish = bool(appendix) or chunk_type.startswith("table")

        if table_id and table_id in seen_table_ids and is_tableish:
            continue

        if appendix and skip_text:
            # Prefer hydrated block only. Optional short caption cue (never a
            # full table dump — those alone were ~4k+ chars per chunk).
            cue = ""
            for line in text.splitlines():
                s = line.strip()
                if not s:
                    continue
                if len(s) > 160:
                    continue
                if s.lower().startswith(("table row", "table card", "structured table")):
                    continue
                cue = s
                break
            body = f"{cue}\n{appendix}" if cue and cue not in appendix else appendix
        elif appendix:
            body = f"{text}\n\n{appendix}" if text else appendix
        else:
            body = text

        if not str(body).strip():
            continue

        emitted += 1
        header = f"[{emitted}] Source: {filename}, Page {page}"
        if meta_bits:
            header = f"{header} | " + " | ".join(meta_bits)
        part = f"{header}\n{body}"
        extra = len(part) + (2 if parts else 0)
        if parts and used + extra > max_chars:
            break
        if not parts and len(part) > max_chars:
            part = part[: max_chars - 20] + "\n…[truncated]"
            extra = len(part)
        parts.append(part)
        used += extra
        if table_id and is_tableish:
            seen_table_ids.add(table_id)

    return "\n\n".join(parts)


def _apply_table_interpretation(
    question: str,
    chunks: List[Dict[str, Any]],
    context: str,
    sources: List[Dict[str, Any]],
    *,
    user_id: str = "",
    document_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Passthrough — retrieved table chunks already sit in ``context``."""
    _ = (question, user_id, document_id, document_ids)
    return context, sources, list(chunks or [])


def _streaming_gate_message(sources: List[Dict[str, Any]]) -> Optional[str]:
    """Table evidence gate removed — always stream the normal answer."""
    _ = sources
    return None


_LEAK_DIRECTIVE_RE = re.compile(
    r"(?i)(must state this value|your final answer must|takeaway value must|"
    r"cite this page|provenance rule|coordinate verification|"
    r"evaluate in order before stating|do not replace it with a neighboring)"
)


def _strip_prompt_leaks(text: str) -> str:
    """Drop echoed prompt directives from user-visible answer text."""
    if not text:
        return text
    kept_lines: List[str] = []
    for line in text.splitlines():
        if line.strip() and _LEAK_DIRECTIVE_RE.search(line):
            sentences = re.split(r"(?<=[.!?])\s+", line.strip())
            line = " ".join(
                s
                for s in sentences
                if s.strip() and not _LEAK_DIRECTIVE_RE.search(s)
            ).strip()
        kept_lines.append(line)
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
    return cleaned or text


def _reconcile_answer_with_verified_cell(
    answer: str,
    sources: List[Dict[str, Any]],
) -> str:
    """Passthrough cleaner — no dose/unit rewrite or verified-cell pinning."""
    _ = sources
    try:
        return _strip_prompt_leaks(answer or "")
    except Exception:
        return answer or ""


def _coerce_source_page(page: Any) -> int:
    try:
        return int(page)
    except (TypeError, ValueError):
        return 0


def _source_chunk_type(chunk: Dict[str, Any]) -> str:
    """Normalize layout/content type for citation UI (table, paragraph, …)."""
    raw = (
        chunk.get("chunk_type")
        or chunk.get("content_type")
        or chunk.get("layout")
        or ""
    )
    value = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "text": "paragraph",
        "para": "paragraph",
        "paragraphs": "paragraph",
        "table_row": "table",
        "tables": "table",
        "figure_caption": "figure",
        "image": "figure",
        "img": "figure",
        "heading": "heading",
        "header": "heading",
        "list_item": "list",
        "bullet": "list",
        "caption": "caption",
        "summary": "summary",
    }
    value = aliases.get(value, value)
    return value or "paragraph"


def _sources_from_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Map retrieve chunks → citation payloads for the UI (text truncated to 300).

    Exact OUT keys (code): text, filename, page, score, confidence, bbox, chunk_type.

    Exact example
    -------------
    IN chunk text length 500 → OUT text length 303 (300 + "...")
    OUT item ILLUSTRATIVE:
      {"text": "The recommended value from Table 1 is ...", "filename": "document.pdf",
       "page": 9, "score": 0.0323, "confidence": 100.0, "bbox": "", "chunk_type": "table"}

    Stream path yields: data: {"type":"sources","data":[<items>]}\n\n  BEFORE tokens.
    """
    out: List[Dict[str, Any]] = []
    for chunk in chunks:
        item: Dict[str, Any] = {
            "text": chunk["text"][:300] + ("..." if len(chunk["text"]) > 300 else ""),
            "filename": chunk["filename"],
            "page": _coerce_source_page(chunk.get("page")),
            "score": float(chunk.get("score") or 0),
            "confidence": float(chunk.get("confidence") or 0),
            "bbox": chunk.get("bbox", "") or "",
            "chunk_type": _source_chunk_type(chunk),
        }
        tid = chunk.get("table_id")
        if tid:
            item["table_id"] = str(tid)
        verified = chunk.get("verified_cell")
        if isinstance(verified, dict) and verified.get("value") is not None:
            item["verified_cell"] = verified
        out.append(item)
    return out


def _classify_turn_intent(
    question: str,
    chat_history: Optional[List[Dict[str, str]]],
    *,
    has_attach: bool,
):
    """Classify this turn so routing does not hard-gate on attachment alone."""
    from app.services.conversation_memory import classify_query_intent

    intent = classify_query_intent(
        question, chat_history, has_attach=has_attach
    )
    logger.info(
        "Query intent=%s has_attach=%s history_turns=%s q=%r",
        intent.value,
        has_attach,
        len(chat_history or []),
        (question or "")[:120],
    )
    return intent


def _should_prefer_chat_memory(
    question: str,
    chat_history: Optional[List[Dict[str, str]]],
    *,
    has_attach: bool,
) -> bool:
    """Prefer session history over corpus/document retrieval for this turn."""
    from app.services.conversation_memory import QueryIntent

    intent = _classify_turn_intent(
        question, chat_history, has_attach=has_attach
    )
    return intent is QueryIntent.CHAT_MEMORY


def _try_special_turn_answer(
    question: str,
    chat_history: Optional[List[Dict[str, str]]],
    *,
    has_attach: bool,
    llm_provider: Optional[str] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Handle capability and chat-memory turns before any retrieve/graph call.

    Attachment must NOT suppress capability or conversation-memory intents.
    Hybrid/document/general return None so the caller continues into RAG.
    """
    from app.services.conversation_memory import QueryIntent

    intent = _classify_turn_intent(
        question, chat_history, has_attach=has_attach
    )
    if intent is QueryIntent.CAPABILITY:
        return _capability_answer(
            question, chat_history, llm_provider=llm_provider
        )
    if intent is QueryIntent.CHAT_MEMORY:
        # Pure memory answers should not re-surface PDF citation chips unless
        # the user is explicitly asking about previously discussed document facts.
        prior = (
            _prior_sources_from_history(chat_history)
            if is_document_oriented_question_safe(question)
            else []
        )
        return _chat_memory_answer(
            question,
            chat_history,
            llm_provider=llm_provider,
            prior_sources=prior,
            user_id=user_id,
            session_id=session_id,
        )
    return None


def is_document_oriented_question_safe(question: str) -> bool:
    from app.services.conversation_memory import is_document_oriented_question

    return is_document_oriented_question(question)


def _capability_answer(
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    *,
    llm_provider: Optional[str] = None,
) -> Dict[str, Any]:
    """Answer product/capability questions without retrieving documents.

    Prior conversation is still injected so a later follow-up about the
    document topic remains coherent after a capability digression.
    """
    provider = normalize_llm_provider(llm_provider)
    history = _format_chat_history(chat_history) if chat_history else ""
    answer = ""
    client = None
    try:
        client = get_llm_client(llm_provider=provider)
        user_content = GREETING_PROMPT.format(question=question)
        if history:
            user_content = (
                f"{history}\n\n"
                "The user is now asking about product capabilities (not document content). "
                f"{user_content}"
            )
        response = client.chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Document AI Analyst for Genova. Answer briefly about "
                        "product capabilities only. Do not discuss invoices, "
                        "project names, or any document content. "
                        "Conversation history is provided only so you stay oriented; "
                        "do not digress into it unless the user asks."
                    ),
                },
                {"role": "user", "content": user_content},
            ],
            model=llm_model_for_provider(provider),
            max_tokens=256,
            temperature=settings.LLM_TEMPERATURE,
        )
        if response and getattr(response, "choices", None):
            answer = (response.choices[0].message.content or "").strip()
    except Exception:
        # Provider failures must not turn a greeting into an error —
        # fall back to the static answer below.
        answer = ""
    if not answer:
        answer = (
            "I can help you upload and analyze PDFs, answer questions with citations, "
            "summarize documents, and generate interactive quizzes. Attach a PDF to "
            "ground answers in that file."
        )
    result: Dict[str, Any] = {"answer": answer, "sources": []}
    usage = getattr(client, "last_usage", None) if client is not None else None
    if isinstance(usage, dict) and usage:
        result["usage"] = usage
    return result


def _memory_text_from_chat_history(
    chat_history: Optional[List[Dict[str, Any]]],
) -> Optional[str]:
    try:
        from app.services.context_compaction import memory_text_from_history
    except Exception:
        return None
    return memory_text_from_history(chat_history)


def _session_context_summary(
    *,
    user_id: Optional[str],
    session_id: Optional[str],
) -> Optional[str]:
    """Load raw ChatSession.context_summary (structured JSON), not prompt prose."""
    if not user_id or not session_id:
        return None
    try:
        from app.database import SessionLocal
        from app.models import ChatSession

        db = SessionLocal()
        try:
            row = (
                db.query(ChatSession)
                .filter(
                    ChatSession.id == session_id,
                    ChatSession.user_id == user_id,
                )
                .first()
            )
            text = str(getattr(row, "context_summary", None) or "").strip()
            return text or None
        finally:
            db.close()
    except Exception as exc:
        logger.debug("Session context_summary load failed: %s", exc)
        return None


def _authoritative_memory_text(
    chat_history: Optional[List[Dict[str, Any]]],
    *,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Optional[str]:
    """Prefer DB structured summary; fall back to prompt history memory blob."""
    raw = _session_context_summary(user_id=user_id, session_id=session_id)
    if raw:
        return raw
    return _memory_text_from_chat_history(chat_history)


def _memory_scope_purpose(question: str) -> str:
    from app.services.conversation_memory import (
        is_historical_conclusion_question,
        is_historical_numerical_recall,
    )

    if is_historical_conclusion_question(question):
        return "conclusion"
    if is_historical_numerical_recall(question):
        return "numerical"
    return "general"


_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.I,
)


def _memory_filenames_from_history(
    chat_history: Optional[List[Dict[str, Any]]],
    *,
    purpose: str = "general",
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> List[str]:
    """Filenames from structured memory scoped by question purpose."""
    mem = _authoritative_memory_text(
        chat_history, user_id=user_id, session_id=session_id
    )
    if not mem:
        return []
    try:
        from app.services.context_compaction import document_scope_from_memory
    except Exception:
        return []
    scope = document_scope_from_memory(mem, purpose=purpose)
    return list(scope.get("filenames") or [])[:12]


def _resolve_owned_document_ids_by_name(
    user_id: str,
    filenames: Sequence[str],
    known_ids: Optional[Sequence[str]] = None,
    *,
    authorized_document_ids: Optional[List[str]] = None,
) -> List[str]:
    """Map remembered filenames/ids to owned Document rows (security-aware)."""
    resolved: List[str] = []
    seen: set = set()

    def _take(doc_id: Any) -> None:
        raw = str(doc_id or "").strip()
        # Ignore filename stubs mistakenly stored as document_id in memory JSON.
        if not raw or raw in seen or not _UUID_RE.match(raw):
            return
        seen.add(raw)
        resolved.append(raw)

    for kid in known_ids or []:
        _take(kid)

    names = [str(n).strip() for n in (filenames or []) if str(n or "").strip()]
    if not names and not resolved:
        return []

    auth: Optional[set] = None
    if authorized_document_ids is not None:
        auth = {str(x) for x in authorized_document_ids if x}
        resolved = [d for d in resolved if d in auth]
        seen = set(resolved)

    if not names:
        return resolved

    try:
        from app.database import SessionLocal
        from app.models import Document
        from sqlalchemy import func, or_

        db = SessionLocal()
        try:
            lowered = [n.lower() for n in names]
            rows = (
                db.query(Document)
                .filter(
                    Document.user_id == user_id,
                    or_(
                        func.lower(Document.original_name).in_(lowered),
                        func.lower(Document.filename).in_(lowered),
                    ),
                )
                .all()
            )
            # Prefer exact original_name matches in the remembered order.
            by_name: Dict[str, str] = {}
            for row in rows:
                for candidate in (
                    (row.original_name or "").strip().lower(),
                    (row.filename or "").strip().lower(),
                ):
                    if candidate and candidate not in by_name:
                        by_name[candidate] = str(row.id)
            for name in names:
                doc_id = by_name.get(name.lower())
                if not doc_id:
                    continue
                if auth is not None and doc_id not in auth:
                    continue
                _take(doc_id)
        finally:
            db.close()
    except Exception as exc:
        logger.warning("Memory document-id resolve failed: %s", exc)
    return resolved


def _memory_constrained_document_ids(
    question: str,
    chat_history: Optional[List[Dict[str, Any]]],
    user_id: str,
    *,
    session_id: Optional[str] = None,
    authorized_document_ids: Optional[List[str]] = None,
) -> List[str]:
    """Hard document scope from structured memory for unattached follow-ups."""
    mem = _authoritative_memory_text(
        chat_history, user_id=user_id, session_id=session_id
    )
    if not mem:
        return []
    try:
        from app.services.context_compaction import document_scope_from_memory
    except Exception:
        return []
    purpose = _memory_scope_purpose(question)
    scope = document_scope_from_memory(mem, purpose=purpose)
    return _resolve_owned_document_ids_by_name(
        user_id,
        scope.get("filenames") or [],
        scope.get("document_ids") or [],
        authorized_document_ids=authorized_document_ids,
    )


def _retrieval_query_with_memory(
    question: str,
    chat_history: Optional[List[Dict[str, Any]]],
    *,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> str:
    """Expand retrieval query with remembered document names when helpful."""
    q = (question or "").strip()
    names = _memory_filenames_from_history(
        chat_history,
        purpose=_memory_scope_purpose(question),
        user_id=user_id,
        session_id=session_id,
    )
    if not names:
        return q
    # Soft expansion only — does not bypass ownership or force filters.
    hint = " ".join(names[:6])
    if hint.lower() in q.lower():
        return q
    return f"{q}\n\nRelevant documents discussed earlier: {hint}"


def _conclusion_priority_block(
    question: str,
    chat_history: Optional[List[Dict[str, Any]]],
    *,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> str:
    """Authoritative prior conclusions for historical-conclusion follow-ups."""
    try:
        from app.services.conversation_memory import is_historical_conclusion_question
        from app.services.context_compaction import format_conclusions_for_prompt
    except Exception:
        return ""
    if not is_historical_conclusion_question(question):
        return ""
    mem = _authoritative_memory_text(
        chat_history, user_id=user_id, session_id=session_id
    )
    if not mem:
        return ""
    block = format_conclusions_for_prompt(mem)
    if not block:
        return ""
    return (
        f"{block}\n\n"
        "Answer the user's historical-conclusion question by restating the "
        "recorded conclusion(s) above first. Use retrieved chunks only to "
        "verify or cite those conclusions from the listed documents. "
        "Do not replace the recorded conclusion with unrelated retrieved content.\n"
    )


def _chat_memory_answer(
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    *,
    llm_provider: Optional[str] = None,
    prior_sources: Optional[List[Dict[str, Any]]] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Answer from chat history only — no corpus retrieval / no document sources."""
    from app.services.conversation_memory import resolve_deterministic_memory_answer

    db = None
    close_db = False
    try:
        if user_id and session_id:
            from app.database import SessionLocal

            db = SessionLocal()
            close_db = True
        deterministic = resolve_deterministic_memory_answer(
            question,
            chat_history,
            db=db,
            user_id=user_id,
            session_id=session_id,
        )
    finally:
        if close_db and db is not None:
            try:
                db.close()
            except Exception:
                pass
    if deterministic:
        return {
            "answer": deterministic,
            "sources": list(prior_sources or []),
        }

    provider = normalize_llm_provider(llm_provider)
    history = _format_chat_history(chat_history) if chat_history else ""
    user_prompt = (
        "Answer ONLY from the conversation history below. "
        "Ignore any attached PDFs or corpus for this turn — the user is asking "
        "about the chat itself or facts they already stated. "
        "Every prior User turn counts — including statements that are not phrased "
        "as questions. When asked for the first/previous question or message, "
        "quote that User turn verbatim. "
        "Conversation memory is continuity only and is NOT verified document evidence. "
        "Do not invent document facts, dosages, or prior conclusions that are not "
        "explicitly present in the history. If the history is insufficient, say you "
        "cannot determine the answer from this chat alone.\n\n"
        f"{history or '(No prior conversation.)'}\n\n"
        f"Current question: {question}\n\nAnswer:"
    )
    answer = ""
    client = None
    try:
        client = get_llm_client(llm_provider=provider)
        response = client.chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Document AI Analyst. Use only the provided chat history. "
                        "Never retrieve or invent document contents. Do not cite PDF filenames "
                        "unless they appear in the chat history."
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
            model=llm_model_for_provider(provider),
            max_tokens=settings.LLM_MAX_NEW_TOKENS,
            temperature=settings.LLM_TEMPERATURE,
        )
        if response and getattr(response, "choices", None):
            answer = (response.choices[0].message.content or "").strip()
    except Exception as exc:
        # Provider credentials (e.g. a HuggingFace user token) may be missing;
        # answer gracefully instead of failing the whole chat request.
        logger.warning("Chat-memory answer unavailable: %s", exc)
    if not answer:
        answer = MALFORMED_OUTPUT_MESSAGE
    result: Dict[str, Any] = {
        "answer": answer,
        "sources": list(prior_sources or []),
    }
    usage = getattr(client, "last_usage", None) if client is not None else None
    if isinstance(usage, dict) and usage:
        result["usage"] = usage
    return result


def _prior_sources_from_history(
    chat_history: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    if not chat_history:
        return []
    from app.services.conversation_memory import last_assistant_sources

    return last_assistant_sources(chat_history)


def _generate_answer_direct(
    question: str,
    user_id: str,
    document_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
    top_k: Optional[int] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    llm_provider: Optional[str] = None,
    session_id: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    authorized_document_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Retrieve-then-generate (non-streaming) for Ollama or Bedrock.

    Exact call sequence for a document-grounded question
    --------------------------------------------------
    1) chunks = retrieve(query=question, user_id=..., document_id=...,
                         top_k=top_k or settings.TOP_K_RERANK)  # default 8
    2) sources = _sources_from_chunks(chunks)
    3) if not chunks → fixed insufficient-info answer, sources=[]
    4) context = _format_context(chunks)
       user_prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)
       (+ history prepended if any)
    5) messages = [
         {"role":"system", "content": SYSTEM_PROMPT},  # from prompts.py
         {"role":"user", "content": user_prompt},
       ]
       response = get_llm_client().chat_completion(
         messages=..., model="qwen2.5:3b", max_tokens=1024, temperature=0.3)
    6) answer = response.choices[0].message.content.strip()
       empty → MALFORMED_OUTPUT_MESSAGE

    Exact OUT: {"answer": str, "sources": list[dict], "usage"?: dict}

    ILLUSTRATIVE answer (not a live model run):
      "No. Table 1 recommends 300 every 2 weeks for those parameters.
       [Source: document.pdf, Page 9]"
    """
    has_attach = bool(document_id or _unique_document_ids(document_ids))
    special = _try_special_turn_answer(
        question,
        chat_history,
        has_attach=has_attach,
        llm_provider=llm_provider,
        user_id=user_id,
        session_id=session_id,
    )
    if special is not None:
        return special

    attach_ids = _unique_document_ids(document_ids)
    retrieve_document_ids = list(document_ids) if document_ids else None
    if not attach_ids and not document_id:
        memory_ids = _memory_constrained_document_ids(
            question,
            chat_history,
            user_id,
            session_id=session_id,
            authorized_document_ids=authorized_document_ids,
        )
        if memory_ids:
            retrieve_document_ids = memory_ids
            logger.info(
                "Memory-scoped retrieval docs=%s purpose=%s",
                memory_ids[:8],
                _memory_scope_purpose(question),
            )

    # No attachments → whole-corpus retrieve (document_ids=None), unless
    # structured memory supplies a hard document scope for follow-ups.
    # Attachments → optional summarize shortcut, else scoped retrieve.
    summarize_pack = (
        _build_attached_summarize_context(question, user_id, attach_ids)
        if attach_ids
        else None
    )
    if summarize_pack:
        context, sources = summarize_pack
    else:
        retrieval_query = _retrieval_query_with_memory(
            question, chat_history, user_id=user_id, session_id=session_id
        )
        with _ai_trace_step(
            "vector_search_hybrid_retrieval",
            input_summary=retrieval_query[:200],
        ):
            chunks = retrieve(
                query=retrieval_query,
                user_id=user_id,
                document_id=document_id,
                document_ids=retrieve_document_ids,
                top_k=top_k or settings.TOP_K_RERANK,
                filters=filters,
                authorized_document_ids=authorized_document_ids,
            )
        sources = _sources_from_chunks(chunks)
        if not chunks:
            # Fall back to session memory when corpus has nothing but history does.
            if chat_history:
                try:
                    from app.services.ai_tracing import mark_early_exit, add_warning

                    mark_early_exit("empty_retrieval_chat_memory")
                    add_warning("Empty retrieval; fell back to chat memory")
                except Exception:
                    pass
                return _chat_memory_answer(
                    question,
                    chat_history,
                    llm_provider=llm_provider,
                    prior_sources=_prior_sources_from_history(chat_history),
                    user_id=user_id,
                    session_id=session_id,
                )
            try:
                from app.services.ai_tracing import mark_early_exit, add_warning

                mark_early_exit("empty_retrieval")
                add_warning("Empty retrieval results")
            except Exception:
                pass
            return {
                "answer": (
                    "I couldn't find sufficient information in the uploaded documents "
                    "to answer this question."
                ),
                "sources": [],
            }
        with _ai_trace_step("context_construction"):
            context = (
                _multi_doc_prompt_prefix(document_ids, chunks) + _format_context(chunks)
            )
            context, sources, chunks = _apply_table_interpretation(
                question,
                chunks,
                context,
                sources,
                user_id=user_id,
                document_id=document_id,
                document_ids=document_ids,
            )

    prompt_chunks: List[Dict[str, Any]] = []
    try:
        if "chunks" in locals() and isinstance(chunks, list):
            prompt_chunks = [c for c in chunks if isinstance(c, dict)]
    except Exception:
        prompt_chunks = []

    with _ai_trace_step("prompt_assembly"):
        resolved = _resolve_runtime_prompts(
            question=question,
            user_id=user_id,
            document_id=document_id,
            document_ids=document_ids,
            chat_history=chat_history,
            retrieved_context=context[:2000] if context else None,
            llm_provider=llm_provider,
            prompt_type="rag",
            session_id=session_id,
        )
        user_prompt = resolved.format_task(context=context, question=question)
        history = _history_for_rag_prompt(
            question, chat_history, has_attach=has_attach
        )
        conclusion_block = _conclusion_priority_block(
            question, chat_history, user_id=user_id, session_id=session_id
        )
        prefix_parts = [p for p in (conclusion_block, history) if p]
        if prefix_parts:
            user_prompt = "\n\n".join(prefix_parts) + f"\n\n{user_prompt}"
        try:
            from app.services.ai_tracing import record_prompt_assembly

            record_prompt_assembly(
                question=question,
                system_prompt=resolved.system_prompt,
                user_prompt=user_prompt,
                context_text=context,
                chunks=prompt_chunks,
            )
        except Exception:
            pass

    try:
        from app.rag.retrieval.rag_debug import record_prompt_assembly as _dbg_prompt

        _dbg_prompt(
            domain=getattr(resolved, "domain", "") or "",
            prompt_type=getattr(resolved, "prompt_type", "") or "rag",
            system_prompt=resolved.system_prompt,
            user_prompt=user_prompt,
            context=context or "",
        )
    except Exception:
        pass

    provider = normalize_llm_provider(llm_provider)
    client = get_llm_client(llm_provider=provider)
    model_id = llm_model_for_provider(provider)
    answer_temp = _answer_temperature(question)
    llm_t0 = time.perf_counter()
    try:
        with _ai_trace_step("llm_request", input_summary=f"{provider}:{model_id}"):
            response = client.chat_completion(
                messages=[
                    {"role": "system", "content": resolved.system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=model_id,
                max_tokens=settings.LLM_MAX_NEW_TOKENS,
                temperature=answer_temp,
            )
    except Exception as exc:
        try:
            from app.services.ai_tracing import record_llm_call

            record_llm_call(
                model_name=model_id,
                provider=provider,
                temperature=answer_temp,
                latency_ms=round((time.perf_counter() - llm_t0) * 1000, 3),
                status="failed",
                error_message=str(exc),
                system_prompt=resolved.system_prompt,
                user_prompt=user_prompt,
                context_text=context,
                chunks=prompt_chunks,
            )
        except Exception:
            pass
        raise
    answer = ""
    if response and getattr(response, "choices", None):
        answer = (response.choices[0].message.content or "").strip()
    if not answer:
        answer = MALFORMED_OUTPUT_MESSAGE
    answer = _reconcile_answer_with_verified_cell(answer, sources)
    from app.security.document_security import validate_generated_output

    answer = validate_generated_output(answer)
    usage = getattr(client, "last_usage", None)
    try:
        from app.services.ai_tracing import record_llm_call

        prompt_ver = None
        try:
            prompt_ver = (
                f"{getattr(resolved, 'domain', '')}:"
                f"{getattr(resolved, 'prompt_type', 'rag')}"
            )
        except Exception:
            prompt_ver = None
        record_llm_call(
            model_name=model_id,
            provider=provider,
            system_prompt_version=prompt_ver,
            temperature=answer_temp,
            usage=usage if isinstance(usage, dict) else None,
            latency_ms=round((time.perf_counter() - llm_t0) * 1000, 3),
            validation_result="empty" if answer == MALFORMED_OUTPUT_MESSAGE else "ok",
            status="success",
            system_prompt=resolved.system_prompt,
            user_prompt=user_prompt,
            context_text=context,
            raw_response=answer,
            chunks=prompt_chunks,
        )
    except Exception:
        pass
    try:
        from app.rag.retrieval.rag_debug import record_answer

        record_answer(answer)
    except Exception:
        pass
    try:
        from app.rag.table_rag.telemetry import emit_table_rag_trace

        emit_table_rag_trace()
    except Exception:
        pass
    result: Dict[str, Any] = {"answer": answer, "sources": sources}
    if isinstance(usage, dict) and usage:
        result["usage"] = usage
    if getattr(settings, "RAG_DEBUG_ENABLED", False):
        try:
            from app.rag.retrieval.rag_debug import current_rag_debug

            trace = current_rag_debug()
            if trace is not None:
                result["debug"] = trace.to_dict(
                    redact=bool(getattr(settings, "RAG_DEBUG_REDACT", True))
                )
        except Exception:
            pass
    return result


def _generate_answer_stream_direct(
    question: str,
    user_id: str,
    document_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
    top_k: Optional[int] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    llm_provider: Optional[str] = None,
    session_id: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    authorized_document_ids: Optional[List[str]] = None,
) -> Generator[str, None, None]:
    """Streaming twin of ``_generate_answer_direct`` (SSE lines for WS/HTTP stream).

    Exact yield order
    -----------------
    1) data: {"type":"sources","data": sources}\\n\\n
    2) if no chunks: one token with insufficient-info message, then done; return
    3) same prompt build as non-stream
    4) chat_completion(..., stream=True) → for each delta:
         data: {"type":"token","data": "<piece>"}\\n\\n
       on exception: data: {"type":"error","data": "..."}\\n\\n
    5) optional data: {"type":"usage","data": {...}}\\n\\n  (Bedrock metadata)
    6) data: {"type":"done"}\\n\\n

    Exact example first events (ILLUSTRATIVE token pieces)
    ------------------------------------------------------
    data: {"type":"sources","data":[{"page":9,"filename":"document.pdf",...}]}
    data: {"type":"token","data":"No"}
    data: {"type":"token","data":". The label"}
    ...
    data: {"type":"done"}
    """
    # Emit immediately so the UI leaves "thinking" before special-turn /
    # memory/retrieve work (those can take seconds on a cold process).
    yield f"data: {json.dumps({'type': 'status', 'data': 'retrieving'})}\n\n"

    has_attach = bool(document_id or _unique_document_ids(document_ids))
    special = _try_special_turn_answer(
        question,
        chat_history,
        has_attach=has_attach,
        llm_provider=llm_provider,
        user_id=user_id,
        session_id=session_id,
    )
    if special is not None:
        yield f"data: {json.dumps({'type': 'sources', 'data': special.get('sources') or []})}\n\n"
        yield f"data: {json.dumps({'type': 'token', 'data': special.get('answer') or ''})}\n\n"
        usage = special.get("usage")
        if isinstance(usage, dict) and usage:
            yield f"data: {json.dumps({'type': 'usage', 'data': usage})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
        return

    attach_ids = _unique_document_ids(document_ids)
    retrieve_document_ids = list(document_ids) if document_ids else None
    if not attach_ids and not document_id:
        memory_ids = _memory_constrained_document_ids(
            question,
            chat_history,
            user_id,
            session_id=session_id,
            authorized_document_ids=authorized_document_ids,
        )
        if memory_ids:
            retrieve_document_ids = memory_ids
            logger.info(
                "Memory-scoped retrieval docs=%s purpose=%s",
                memory_ids[:8],
                _memory_scope_purpose(question),
            )

    # No attachments → whole-corpus retrieve (document_ids=None), unless
    # structured memory supplies a hard document scope for follow-ups.
    # Attachments → optional summarize shortcut, else scoped retrieve.
    summarize_pack = (
        _build_attached_summarize_context(question, user_id, attach_ids)
        if attach_ids
        else None
    )
    if summarize_pack:
        with _ai_trace_step("attached_document_summarize"):
            context, sources = summarize_pack
    else:
        retrieval_query = _retrieval_query_with_memory(
            question, chat_history, user_id=user_id, session_id=session_id
        )
        with _ai_trace_step(
            "vector_search_hybrid_retrieval",
            input_summary=retrieval_query[:200],
        ):
            chunks = retrieve(
                query=retrieval_query,
                user_id=user_id,
                document_id=document_id,
                document_ids=retrieve_document_ids,
                top_k=top_k or settings.TOP_K_RERANK,
                filters=filters,
                authorized_document_ids=authorized_document_ids,
            )
        sources = _sources_from_chunks(chunks)
        if not chunks:
            try:
                from app.services.ai_tracing import mark_early_exit, add_warning

                if chat_history:
                    mark_early_exit("empty_retrieval_chat_memory")
                    add_warning("Empty retrieval; fell back to chat memory")
                else:
                    mark_early_exit("empty_retrieval")
                    add_warning("Empty retrieval results")
            except Exception:
                pass
            if chat_history:
                result = _chat_memory_answer(
                    question,
                    chat_history,
                    llm_provider=llm_provider,
                    prior_sources=_prior_sources_from_history(chat_history),
                    user_id=user_id,
                    session_id=session_id,
                )
                yield f"data: {json.dumps({'type': 'sources', 'data': result.get('sources') or []})}\n\n"
                yield f"data: {json.dumps({'type': 'token', 'data': result.get('answer') or ''})}\n\n"
                usage = result.get("usage")
                if isinstance(usage, dict) and usage:
                    yield f"data: {json.dumps({'type': 'usage', 'data': usage})}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                return
            msg = (
                "I couldn't find sufficient information in the uploaded documents "
                "to answer this question."
            )
            yield f"data: {json.dumps({'type': 'sources', 'data': []})}\n\n"
            yield f"data: {json.dumps({'type': 'token', 'data': msg})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return
        with _ai_trace_step("context_construction"):
            context = (
                _multi_doc_prompt_prefix(document_ids, chunks) + _format_context(chunks)
            )
            context, sources, chunks = _apply_table_interpretation(
                question,
                chunks,
                context,
                sources,
                user_id=user_id,
                document_id=document_id,
                document_ids=document_ids,
            )
        try:
            from app.rag.table_rag.telemetry import emit_table_rag_trace

            # Stream path does not post-reconcile tokens; emit selector/rewrite
            # metrics after interpretation so production traces still land.
            emit_table_rag_trace()
        except Exception:
            pass

    yield f"data: {json.dumps({'type': 'sources', 'data': sources})}\n\n"
    # Keep the chunk list used for the prompt (summarize path may not set it).
    prompt_chunks: List[Dict[str, Any]] = []
    try:
        if "chunks" in locals() and isinstance(chunks, list):
            prompt_chunks = [c for c in chunks if isinstance(c, dict)]
    except Exception:
        prompt_chunks = []

    with _ai_trace_step("prompt_assembly"):
        resolved = _resolve_runtime_prompts(
            question=question,
            user_id=user_id,
            document_id=document_id,
            document_ids=document_ids,
            chat_history=chat_history,
            retrieved_context=context[:2000] if context else None,
            llm_provider=llm_provider,
            prompt_type="rag",
            session_id=session_id,
        )
        user_prompt = resolved.format_task(context=context, question=question)
        history = _history_for_rag_prompt(
            question, chat_history, has_attach=has_attach
        )
        conclusion_block = _conclusion_priority_block(
            question, chat_history, user_id=user_id, session_id=session_id
        )
        prefix_parts = [p for p in (conclusion_block, history) if p]
        if prefix_parts:
            user_prompt = "\n\n".join(prefix_parts) + f"\n\n{user_prompt}"
        try:
            from app.services.ai_tracing import record_prompt_assembly

            record_prompt_assembly(
                question=question,
                system_prompt=resolved.system_prompt,
                user_prompt=user_prompt,
                context_text=context,
                chunks=prompt_chunks,
            )
        except Exception:
            pass

    provider = normalize_llm_provider(llm_provider)
    model_id = llm_model_for_provider(provider)
    # Hard table-evidence failures must not stream a definitive answer then
    # append an ambiguity warning — replace up front when already known.
    gate_msg = _streaming_gate_message(sources)
    if gate_msg:
        msg = gate_msg
        try:
            from app.services.ai_tracing import mark_early_exit

            mark_early_exit("table_evidence_gate")
        except Exception:
            pass
        try:
            from app.rag.table_rag.telemetry import record_reconcile_action

            record_reconcile_action("abstain_replaced")
            emit_table_rag_trace = None
            try:
                from app.rag.table_rag.telemetry import emit_table_rag_trace as _emit

                emit_table_rag_trace = _emit
            except Exception:
                pass
            if emit_table_rag_trace:
                emit_table_rag_trace()
        except Exception:
            pass
        yield f"data: {json.dumps({'type': 'token', 'data': msg})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
        return

    llm_t0 = time.perf_counter()
    answer_parts: List[str] = []
    llm_step = None
    try:
        from app.services.ai_tracing import begin_step

        llm_step = begin_step("llm_stream", input_summary=f"{provider}:{model_id}")
    except Exception:
        llm_step = None
    try:
        yield f"data: {json.dumps({'type': 'status', 'data': 'generating'})}\n\n"
        client = get_llm_client(llm_provider=provider)
        answer_temp = _answer_temperature(question)
        stream = client.chat_completion(
            messages=[
                {"role": "system", "content": resolved.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=model_id,
            max_tokens=settings.LLM_MAX_NEW_TOKENS,
            temperature=answer_temp,
            stream=True,
        )
        for stream_chunk in stream:
            if stream_chunk.choices and stream_chunk.choices[0].delta.content:
                piece = stream_chunk.choices[0].delta.content
                answer_parts.append(piece)
                yield f"data: {json.dumps({'type': 'token', 'data': piece})}\n\n"
        usage = getattr(client, "last_usage", None)
        try:
            from app.services.ai_tracing import end_step, record_llm_call

            end_step(llm_step, status="success")
            prompt_ver = None
            try:
                prompt_ver = (
                    f"{getattr(resolved, 'domain', '')}:"
                    f"{getattr(resolved, 'prompt_type', 'rag')}"
                )
            except Exception:
                prompt_ver = None
            record_llm_call(
                model_name=model_id,
                provider=provider,
                system_prompt_version=prompt_ver,
                temperature=answer_temp,
                usage=usage if isinstance(usage, dict) else None,
                latency_ms=round((time.perf_counter() - llm_t0) * 1000, 3),
                validation_result="ok",
                status="success",
                system_prompt=resolved.system_prompt,
                user_prompt=user_prompt,
                context_text=context,
                raw_response="".join(answer_parts),
                chunks=prompt_chunks,
                metadata={"stream": True},
            )
        except Exception:
            logger.debug("AI trace llm_stream success record skipped", exc_info=True)
        if isinstance(usage, dict) and usage:
            yield f"data: {json.dumps({'type': 'usage', 'data': usage})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'usage': usage})}\n\n"
            return
    except Exception as e:
        logger.error("Direct stream error (%s): %s", provider, e)
        try:
            from app.services.ai_tracing import end_step, record_llm_call

            end_step(llm_step, error=e)
            record_llm_call(
                model_name=model_id,
                provider=provider,
                temperature=_answer_temperature(question),
                latency_ms=round((time.perf_counter() - llm_t0) * 1000, 3),
                status="failed",
                error_message=str(e),
                system_prompt=resolved.system_prompt,
                user_prompt=user_prompt,
                context_text=context,
                raw_response="".join(answer_parts) or None,
                chunks=prompt_chunks,
                metadata={"stream": True},
            )
        except Exception:
            logger.debug("AI trace llm_stream failure record skipped", exc_info=True)
        yield f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"
        return

    yield f"data: {json.dumps({'type': 'done'})}\n\n"


@trace_function(
    "generate_answer",
    metadata_factory=lambda question, user_id, document_id=None, **kwargs: {
        "user_id": user_id,
        "document_id": document_id,
        "llm_model": settings.LLM_MODEL,
    },
)
def generate_answer(
    question: str,
    user_id: str,
    document_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
    top_k: Optional[int] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    llm_provider: Optional[str] = None,
    session_id: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    authorized_document_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Public non-streaming entry used by ``/chat/ask``."""
    if getattr(settings, "RAG_DEBUG_ENABLED", False):
        try:
            from app.rag.retrieval.rag_debug import begin_rag_debug

            begin_rag_debug(question)
        except Exception:
            pass
    try:
        from app.rag.table_rag.telemetry import begin_table_rag_trace

        begin_table_rag_trace(
            question=question,
            document_id=str(document_id or ""),
        )
    except Exception:
        pass
    provider = normalize_llm_provider(llm_provider)

    # ── Interactive quiz (conversation / document / summary) ─
    quiz_intent = _maybe_quiz_intent(question, document_id, document_ids)
    if quiz_intent is not None:
        from app.rag.utils.quiz import generate_quiz_response

        try:
            from app.services.ai_tracing import mark_early_exit, set_request_type

            set_request_type("quiz")
            mark_early_exit("quiz")
        except Exception:
            pass
        try:
            # Still resolve/log domain + prompt selection for observability.
            _resolve_runtime_prompts(
                question=question,
                user_id=user_id,
                document_id=document_id,
                document_ids=document_ids,
                chat_history=chat_history,
                retrieved_context=None,
                llm_provider=provider,
                prompt_type="rag",
                session_id=session_id,
            )
            return generate_quiz_response(
                question,
                user_id,
                document_id=document_id,
                document_ids=document_ids,
                chat_history=chat_history,
                top_k=top_k,
                llm_provider=provider,
                intent=quiz_intent,
            )
        except Exception as e:
            logger.error("Quiz generation error: %s", e)
            raise ExternalServiceException("Quiz", str(e)) from e

    # ── Capability / chat-memory (attachment must not suppress these) ───────
    has_attach = bool(document_id or document_ids)
    special = _try_special_turn_answer(
        question,
        chat_history,
        has_attach=has_attach,
        llm_provider=provider,
        user_id=user_id,
        session_id=session_id,
    )
    if special is not None:
        try:
            from app.services.ai_tracing import mark_early_exit, set_request_type

            set_request_type("special_turn")
            mark_early_exit("special_turn")
        except Exception:
            pass
        return special

    # Local Ollama / Bedrock: direct retrieve-then-generate
    if provider in {"ollama", "bedrock"} or (
        provider != "huggingface" and settings.uses_direct_rag_llm
    ):
        label = "Bedrock" if provider == "bedrock" else "Ollama"
        try:
            return _generate_answer_direct(
                question,
                user_id,
                document_id,
                document_ids,
                top_k,
                chat_history,
                llm_provider=provider,
                session_id=session_id,
                filters=filters,
                authorized_document_ids=authorized_document_ids,
            )
        except Exception as e:
            logger.error("%s direct RAG error: %s", label, e)
            raise ExternalServiceException(label, str(e)) from e

    # ── Run HuggingFace ReAct Agent ──────────────────
    try:
        executor, pdf_tool, formatted_history = get_agent_executor(
            user_id,
            document_id=document_id,
            document_ids=document_ids,
            top_k=top_k,
            chat_history=chat_history,
            question=question,
            filters=filters,
            authorized_document_ids=authorized_document_ids,
        )
        result = executor.invoke({"input": question, "chat_history": formatted_history})

        raw_answer = result.get("output", "")
        try:
            answer = parse_agent_output(raw_answer)
        except OutputParserError as e:
            logger.warning(f"Rejected malformed LLM output: {e}")
            answer = MALFORMED_OUTPUT_MESSAGE
        from app.security.document_security import validate_generated_output

        answer = validate_generated_output(answer)

        # Retrieve sources from the PDF tool if it was used
        sources = [
            {
                "text": chunk["text"][:300] + ("..." if len(chunk["text"]) > 300 else ""),
                "filename": chunk["filename"],
                "page": chunk["page"],
                "score": chunk["score"],
                "confidence": chunk.get("confidence", 0),
                "bbox": chunk.get("bbox", ""),
                "chunk_type": _source_chunk_type(chunk),
            }
            for chunk in getattr(pdf_tool, "last_sources", [])
        ]

        return {"answer": answer, "sources": sources}

    except (OutputParserError, ValueError) as e:
        logger.warning(f"Agent output error: {e}")
        return {"answer": MALFORMED_OUTPUT_MESSAGE, "sources": []}
    except Exception as e:
        logger.error(f"Agent execution error: {e}")
        raise ExternalServiceException("HuggingFace", str(e)) from e


@trace_function(
    "generate_answer_stream",
    metadata_factory=lambda question, user_id, document_id=None, **kwargs: {
        "user_id": user_id,
        "document_id": document_id,
        "llm_model": settings.LLM_MODEL,
    },
)
def generate_answer_stream(
    question: str,
    user_id: str,
    document_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
    top_k: Optional[int] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    llm_provider: Optional[str] = None,
    session_id: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    authorized_document_ids: Optional[List[str]] = None,
) -> Generator[str, None, None]:
    """Public streaming entry for WebSocket ``/chat/ws`` and ``POST /chat/ask/stream``.

    Exact branch order (mirrors generate_answer)
    --------------------------------------------
    1) quiz intent → sources → tokens → quiz → done
    2) greeting → stream tokens (no sources content) → done
    3) ollama/bedrock → yield from _generate_answer_stream_direct(...)
    4) else HF ReAct executor.stream → sources once from pdf_tool → token answer → done

    Exact example (default Ollama dashboard ask)
    --------------------------------------------
    generate_answer_stream(question=<table question>, user_id=..., document_id=...)
      → sources event, then token events, then done
    """
    if getattr(settings, "RAG_DEBUG_ENABLED", False):
        try:
            from app.rag.retrieval.rag_debug import begin_rag_debug

            begin_rag_debug(question)
        except Exception:
            pass
    try:
        from app.rag.table_rag.telemetry import begin_table_rag_trace

        begin_table_rag_trace(
            question=question,
            document_id=str(document_id or ""),
        )
    except Exception:
        pass
    provider = normalize_llm_provider(llm_provider)

    # ── Interactive quiz ─────────────────────────────
    quiz_intent = _maybe_quiz_intent(question, document_id, document_ids)
    if quiz_intent is not None:
        from app.rag.utils.quiz import generate_quiz_stream

        try:
            _resolve_runtime_prompts(
                question=question,
                user_id=user_id,
                document_id=document_id,
                document_ids=document_ids,
                chat_history=chat_history,
                retrieved_context=None,
                llm_provider=provider,
                prompt_type="rag",
                session_id=session_id,
            )
            yield from generate_quiz_stream(
                question,
                user_id,
                document_id=document_id,
                document_ids=document_ids,
                chat_history=chat_history,
                top_k=top_k,
                llm_provider=provider,
                intent=quiz_intent,
            )
        except Exception as e:
            logger.error("Quiz stream error: %s", e)
            yield f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        return

    # ── Capability / chat-memory (attachment must not suppress these) ────────
    has_attach = bool(document_id or document_ids)
    special = _try_special_turn_answer(
        question,
        chat_history,
        has_attach=has_attach,
        llm_provider=provider,
        user_id=user_id,
        session_id=session_id,
    )
    if special is not None:
        yield f"data: {json.dumps({'type': 'sources', 'data': special.get('sources') or []})}\n\n"
        yield f"data: {json.dumps({'type': 'token', 'data': special.get('answer') or ''})}\n\n"
        usage = special.get("usage")
        if isinstance(usage, dict) and usage:
            yield f"data: {json.dumps({'type': 'usage', 'data': usage})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
        return

    if provider in {"ollama", "bedrock"} or (
        provider != "huggingface" and settings.uses_direct_rag_llm
    ):
        yield from _generate_answer_stream_direct(
            question,
            user_id,
            document_id,
            document_ids,
            top_k,
            chat_history,
            llm_provider=provider,
            session_id=session_id,
            filters=filters,
            authorized_document_ids=authorized_document_ids,
        )
        return

    # ── Run HuggingFace ReAct Agent ──────────────────
    try:
        executor, pdf_tool, formatted_history = get_agent_executor(
            user_id,
            document_id=document_id,
            document_ids=document_ids,
            top_k=top_k,
            chat_history=chat_history,
            question=question,
            filters=filters,
            authorized_document_ids=authorized_document_ids,
        )

        sources_sent = False

        for step in executor.stream({"input": question, "chat_history": formatted_history}):
            if "actions" in step:
                continue

            elif "intermediate_steps" in step:
                if not sources_sent and getattr(pdf_tool, "last_sources", []):
                    sources = [
                        {
                            "text": chunk["text"][:300] + ("..." if len(chunk["text"]) > 300 else ""),
                            "filename": chunk["filename"],
                            "page": chunk["page"],
                            "score": chunk["score"],
                            "confidence": chunk.get("confidence", 0),
                            "bbox": chunk.get("bbox", ""),
                            "chunk_type": _source_chunk_type(chunk),
                        }
                        for chunk in pdf_tool.last_sources
                    ]
                    yield f"data: {json.dumps({'type': 'sources', 'data': sources})}\n\n"
                    sources_sent = True

            elif "output" in step:
                full_answer = step["output"]
                try:
                    clean_answer = parse_agent_output(full_answer)
                except OutputParserError as e:
                    logger.warning(f"Rejected malformed streamed LLM output: {e}")
                    clean_answer = MALFORMED_OUTPUT_MESSAGE
                from app.security.document_security import validate_generated_output

                clean_answer = validate_generated_output(clean_answer)
                yield f"data: {json.dumps({'type': 'token', 'data': clean_answer})}\n\n"

    except Exception as e:
        logger.error(f"Agent streaming error: {e}")
        yield f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"

    yield f"data: {json.dumps({'type': 'done'})}\n\n"


# =============================================================================
# PIPELINE FLOW WITH EXACT EXAMPLE
# =============================================================================
#
# Shared question Q:
#   "According to the schedule table, what value applies?"
#
# A. Actual input into this file (dashboard /ask or /ask/stream)
#    question: str = Q
#    user_id: str
#    document_id: str | None   # selected PDF
#    chat_history: list[dict]  # [] on first turn
#    top_k: Optional[int]      # usually None → agent uses TOP_K_RERANK (8)
#
# B. Ollama direct path (VERIFIED default: LLM_PROVIDER=ollama)
#    is_greeting(Q) → False
#    _generate_answer_direct / _generate_answer_stream_direct
#      retrieve(Q, user_id, document_id, top_k=8)
#      _sources_from_chunks(chunks)
#      _format_context(chunks)
#      user_prompt = RAG_PROMPT_TEMPLATE.format(context=..., question=Q)
#      messages = [SYSTEM_PROMPT, user_prompt]
#      get_llm_client().chat_completion(model="qwen2.5:3b", max_tokens=1024,
#                                       temperature=0.3, stream=...)
#    OUT non-stream: {"answer": str, "sources": list}
#    OUT stream: SSE sources → token* → done
#
# C. HuggingFace ReAct path (LLM_PROVIDER=huggingface)
#    get_agent_executor → tools [PDFSearchTool, MathTool, WebSearchTool]
#    executor.invoke/stream → parse_agent_output → sources from pdf_tool.last_sources
#
# D. Representative prompt shape (exact template fields; chunk text ILLUSTRATIVE)
#    system: SYSTEM_PROMPT (cite [Source: filename, Page X], answer only from context)
#    user: RAG_PROMPT_TEMPLATE with
#      ## Document Context
#      [1] Source: document.pdf, Page 9
#      ... every 4 weeks ...
#      ## User Question
#      Q
#      ## Instructions ... ## Answer
#
# -----------------------------------------------------------------------------
# COMPLETE END-TO-END EXAMPLE (ALL SIX FILES) — ASK PATH
# -----------------------------------------------------------------------------
#
# User question → embeddings.py → vectorstore.py + bm25.py → retriever.py
#   → reranker.py (if enabled) → agent.py → LLM → final answer + sources
#
# Compact table (default config: hybrid ON, RERANKER_ENABLED=False, Ollama):
#
# Step | File/function | Input | Processing | Output | Next step
# -----|---------------|-------|------------|--------|----------
# 0 | agent.generate_answer(_stream) | Q, user_id, document_id | branch: not greeting; uses_ollama_llm | call direct helper | 1
# 1 | agent._generate_answer_* | same | top_k = top_k or TOP_K_RERANK (8) | retrieve(...) | 2
# 2 | retriever.transform_query | Q | LLM rewrite ≤3 + original; dedupe; cap 4 | list[str] search queries | 3
# 3 | embeddings.embed_query | one search_query | cache → Ollama nomic (search_query: prefix) | List[float] len 768 | 4
# 4 | vectorstore.query_chunks | embedding, user_id, document_id, top_k=8 | Chroma cosine NN; where document_id $eq; score=1-distance | list[dict] semantic hits | 5
# 5 | bm25.query_bm25 | same search_query string, filters, top_k=8 | tokenize; BM25Okapi.get_scores; raw scores | list[dict] lexical hits | 6
# 6 | retriever.rrf_merge | vector_results, bm25_results, k=60 | score += 1/(k+rank) per list | list with rrf_score → renamed score | 7
# 7 | retriever._merge_candidates | all variant hits | dedupe doc|page|text[:200] | unique candidates | 8
# 8 | reranker.get_reranker | (none) | RERANKER_ENABLED False → None | None | 9a
# 9a | retriever sort+slice | candidates | sort by score; [:TOP_K_RERANK=8]; confidence % | ≤8 chunks | 10
# 9b | (alt) Reranker.rerank | Q, candidates, top_k=8 | only if enabled; Bedrock Cohere Rerank 3.5 | ≤8 with rerank_score | 10
# 10 | agent._sources_from_chunks | chunks | truncate text 300 | sources for UI | 11
# 11 | agent._format_context | chunks | "[i] Source: file, Page N\\ntext" | context str | 12
# 12 | prompts + get_llm_client | context + Q | SYSTEM + RAG_PROMPT; chat_completion qwen2.5:3b | answer str / token stream | UI
#
# Index-time (once per upload), for completeness:
#   vectorstore.store_chunks → bm25.store_bm25_index + embed_documents + collection.add
#
# VERIFIED from config.py: nomic-embed-text/768, chroma_db_ollama_nomic, hybrid True,
#   RRF_K=60, TOP_K_RETRIEVAL=20, TOP_K_RERANK=8, RERANKER_ENABLED=False,
#   LLM qwen2.5:3b temp 0.3 max 1024.
# ILLUSTRATIVE (not live-run): exact float vectors, BM25/RRF numeric scores,
#   rewrite paraphrase strings, chunk page text, final model wording.
# =============================================================================
