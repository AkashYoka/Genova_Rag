"""Conversation context compaction — token budget + history rewrite."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.services import context_compaction as cc
from app.services.conversation_memory import build_prompt_history


def _msg(role: str, content: str, mid: str | None = None) -> dict:
    out = {"role": role, "content": content}
    if mid:
        out["id"] = mid
    return out


def test_count_tokens_not_raw_character_length():
    text = "IgE 250 IU/mL weight 55 kg dose recommendation"
    tokens = cc.count_tokens(text)
    assert tokens > 0
    # Must not equal character length (char-count substitute ban).
    assert tokens != len(text)
    assert tokens < len(text)


def test_short_conversation_never_compacts(monkeypatch):
    settings = cc.get_settings()
    monkeypatch.setattr(settings, "CONTEXT_COMPACTION_ENABLED", True)
    monkeypatch.setattr(settings, "CONTEXT_COMPACTION_THRESHOLD", 0.80)
    monkeypatch.setattr(settings, "BEDROCK_CONTEXT_WINDOW_TOKENS", 128000)

    messages = [
        _msg("user", "Hello", "1"),
        _msg("assistant", "Hi there", "2"),
    ]
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = None
    out, stats = cc.maybe_compact_session_history(
        db, user_id="u1", session_id="s1", messages=messages
    )
    assert stats["triggered"] is False
    assert len(out) == 2
    assert out[0]["content"] == "Hello"


def test_apply_compacted_history_keeps_recent():
    older = [_msg("user", f"fact {i}", str(i)) for i in range(10)]
    recent = [
        _msg("user", "latest question", "10"),
        _msg("assistant", "latest answer", "11"),
    ]
    messages = older + recent
    out = cc.apply_compacted_history(
        messages, summary="[Conversation memory]\nobjective: dosing", recent_limit=2
    )
    assert out[0]["_compacted_memory"] is True
    assert "[Conversation memory]" in out[0]["content"]
    assert out[-2]["content"] == "latest question"
    assert out[-1]["content"] == "latest answer"
    assert len(out) == 3


def test_build_prompt_history_emits_memory_block():
    messages = [
        {
            "role": "assistant",
            "content": "[Conversation memory]\nDocuments discussed: xolair.pdf",
            "_compacted_memory": True,
        },
        {"role": "user", "content": "What dose for IgE 250?"},
        {"role": "assistant", "content": "300 mg every 4 weeks"},
    ]
    text = build_prompt_history(messages, recent_limit=4)
    assert "Conversation memory" in text
    assert "verified source evidence" in text or "document evidence" in text
    assert "What dose for IgE 250?" in text


def test_compaction_triggers_and_persists(monkeypatch):
    settings = cc.get_settings()
    monkeypatch.setattr(settings, "CONTEXT_COMPACTION_ENABLED", True)
    monkeypatch.setattr(settings, "CONTEXT_COMPACTION_THRESHOLD", 0.01)
    monkeypatch.setattr(settings, "CONTEXT_RECENT_MESSAGES", 4)
    monkeypatch.setattr(settings, "BEDROCK_CONTEXT_WINDOW_TOKENS", 2000)
    monkeypatch.setattr(settings, "CONTEXT_RESERVED_OUTPUT_TOKENS", 100)
    monkeypatch.setattr(settings, "CONTEXT_SYSTEM_PROMPT_RESERVE_TOKENS", 100)
    monkeypatch.setattr(settings, "CONTEXT_RAG_RESERVE_TOKENS", 100)

    def fake_summary(**kwargs):
        return (
            "[Conversation memory]\nConversation objective: Xolair dosing Q&A\n"
            "Documents discussed: xolair_prescribing.pdf",
            {"api_calls": 1, "latency_ms": 12.0, "estimated_cost_usd": 0.0001},
        )

    monkeypatch.setattr(cc, "_summarize_with_llm", fake_summary)

    messages = []
    for i in range(20):
        messages.append(
            _msg(
                "user",
                f"Case {i}: asthma patient IgE {200 + i} IU/mL weight {50 + i} kg. "
                f"What labeled XOLAIR dose and frequency applies for this profile?",
                f"u{i}",
            )
        )
        messages.append(
            _msg(
                "assistant",
                f"For case {i} the label recommends a specific dose from Table 1 "
                f"based on IgE and body weight bands with citation page 5.",
                f"a{i}",
            )
        )

    session = SimpleNamespace(
        context_summary=None,
        context_summary_version=0,
        context_summary_upto_message_id=None,
        context_summary_message_count=None,
        context_tokens_before=None,
        context_tokens_after=None,
        context_summary_updated_at=None,
    )
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = session

    out, stats = cc.maybe_compact_session_history(
        db, user_id="u1", session_id="s1", messages=messages, llm_provider="bedrock"
    )
    assert stats["triggered"] is True
    assert stats["tokens_after"] < stats["tokens_before"]
    assert stats["compression_ratio"] < 1.0
    assert out[0].get("_compacted_memory") is True
    assert session.context_summary and "Conversation memory" in session.context_summary
    assert session.context_summary_version == 1
    db.commit.assert_called()


def test_summarizer_failure_uses_fallback(monkeypatch):
    settings = cc.get_settings()
    monkeypatch.setattr(settings, "CONTEXT_COMPACTION_ENABLED", True)
    monkeypatch.setattr(settings, "CONTEXT_COMPACTION_THRESHOLD", 0.05)
    monkeypatch.setattr(settings, "CONTEXT_RECENT_MESSAGES", 4)
    monkeypatch.setattr(
        cc,
        "usable_input_budget_tokens",
        lambda *, llm_provider=None: 400,
    )

    monkeypatch.setattr(
        cc,
        "_summarize_with_llm",
        lambda **kwargs: (None, {"api_calls": 1, "error": "boom"}),
    )
    # Ensure no stale per-session lock from other tests.
    cc._SESSION_LOCKS.clear()

    messages = []
    for i in range(20):
        messages.append(
            _msg(
                "user",
                f"Important fact number {i} about project PersistenceTest with "
                f"extra detail for token budget pressure on the compaction path "
                f"including entities, preferences, and unresolved follow-ups.",
                f"fb-u{i}",
            )
        )
        messages.append(
            _msg(
                "assistant",
                f"Acknowledged PersistenceTest fact {i}; retain for follow-up.",
                f"fb-a{i}",
            )
        )
    session = SimpleNamespace(
        context_summary=None,
        context_summary_version=0,
        context_summary_upto_message_id=None,
        context_summary_message_count=None,
        context_tokens_before=None,
        context_tokens_after=None,
        context_summary_updated_at=None,
    )
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = session
    # refresh() is a no-op for SimpleNamespace sessions in unit tests.
    db.refresh = MagicMock()
    out, stats = cc.maybe_compact_session_history(
        db, user_id="u1", session_id="s-fallback", messages=messages
    )
    assert stats["triggered"] is True, stats
    assert stats["summarizer"].get("fallback_digest") is True
    assert "PersistenceTest" in out[0]["content"] or "fact" in out[0]["content"].lower()


def test_disabled_compaction_noop(monkeypatch):
    settings = cc.get_settings()
    monkeypatch.setattr(settings, "CONTEXT_COMPACTION_ENABLED", False)
    messages = [_msg("user", "x" * 5000, "1")]
    db = MagicMock()
    out, stats = cc.maybe_compact_session_history(
        db, user_id="u1", session_id="s1", messages=messages
    )
    assert stats["triggered"] is False
    assert out[0]["content"].startswith("x")
