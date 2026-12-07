"""Structured conversation memory merge + evidence routing regressions."""
from __future__ import annotations

from app.services import context_compaction as cc
from app.services.conversation_memory import (
    QueryIntent,
    build_prompt_history,
    classify_query_intent,
    requires_document_evidence,
)


def test_merge_preserves_prior_document_facts_and_records_conflicts():
    prior = {
        "objective": "Compare prescribing labels",
        "documents": [
            {"filename": "rozlytrek_prescribing.pdf", "document_id": "doc-a"},
            {"filename": "lucentis_prescribing.pdf", "document_id": "doc-b"},
        ],
        "findings_by_document": [
            {
                "filename": "rozlytrek_prescribing.pdf",
                "document_id": "doc-a",
                "findings": [{"text": "Indicated for ROS1-positive NSCLC", "page": 3}],
            }
        ],
        "numerical_values": [
            {
                "value": "600",
                "unit": "mg",
                "meaning": "adult daily dose",
                "filename": "rozlytrek_prescribing.pdf",
                "document_id": "doc-a",
                "page": 2,
            }
        ],
        "comparisons": [],
        "conclusions": [
            {
                "text": "Rozlytrek and Lucentis treat different disease areas",
                "based_on_documents": [
                    "rozlytrek_prescribing.pdf",
                    "lucentis_prescribing.pdf",
                ],
                "status": "supported",
            }
        ],
        "exceptions_conditions": [],
        "unresolved": [],
        "source_refs": [],
        "legacy_prose": "",
    }
    delta = {
        "objective": "Also review adverse reactions",
        "documents": [{"filename": "dupixent_fpi.pdf", "document_id": "doc-c"}],
        "findings_by_document": [
            {
                "filename": "dupixent_fpi.pdf",
                "findings": [{"text": "Used for atopic dermatitis", "page": 1}],
            }
        ],
        "numerical_values": [
            {
                "value": "300",
                "unit": "mg",
                "meaning": "adult daily dose",
                "filename": "rozlytrek_prescribing.pdf",
                "document_id": "doc-a",
                "page": 2,
            }
        ],
        "conclusions": [],
        "comparisons": [],
        "exceptions_conditions": [],
        "unresolved": [],
        "source_refs": [],
        "legacy_prose": "",
    }

    merged = cc.merge_structured_memory(prior, delta)

    filenames = {
        (d.get("filename") if isinstance(d, dict) else d)
        for d in merged["documents"]
    }
    assert "rozlytrek_prescribing.pdf" in filenames
    assert "lucentis_prescribing.pdf" in filenames
    assert "dupixent_fpi.pdf" in filenames

    # Prior finding survives later cycles.
    roz_findings = next(
        b
        for b in merged["findings_by_document"]
        if b.get("filename") == "rozlytrek_prescribing.pdf"
    )
    assert any("ROS1" in (f.get("text") or "") for f in roz_findings["findings"])

    # Conflicting number retained + conflict recorded (no silent overwrite).
    values = {
        (n.get("value"), n.get("meaning"), n.get("filename"))
        for n in merged["numerical_values"]
        if isinstance(n, dict)
    }
    assert ("600", "adult daily dose", "rozlytrek_prescribing.pdf") in values
    assert ("300", "adult daily dose", "rozlytrek_prescribing.pdf") in values
    assert any(
        isinstance(c, dict) and c.get("status") == "conflict"
        for c in merged["comparisons"]
    )

    # Prior conclusion not wiped by unrelated delta.
    assert any(
        "different disease areas" in (c.get("text") or "")
        for c in merged["conclusions"]
        if isinstance(c, dict)
    )


def test_incremental_merge_does_not_drop_earlier_docs_when_serializing():
    prior_text = cc.serialize_structured_memory(
        {
            "objective": "Oncology vs ophthalmology labels",
            "documents": [{"filename": "rozlytrek_prescribing.pdf"}],
            "findings_by_document": [
                {
                    "filename": "rozlytrek_prescribing.pdf",
                    "findings": [{"text": "Kinase inhibitor", "page": 2}],
                }
            ],
            "numerical_values": [],
            "exceptions_conditions": [],
            "comparisons": [
                {
                    "documents": [
                        "rozlytrek_prescribing.pdf",
                        "lucentis_prescribing.pdf",
                    ],
                    "claim": "Different therapeutic areas",
                    "status": "differ",
                }
            ],
            "conclusions": [
                {
                    "text": "Labels are not interchangeable",
                    "based_on_documents": [
                        "rozlytrek_prescribing.pdf",
                        "lucentis_prescribing.pdf",
                    ],
                    "status": "supported",
                }
            ],
            "unresolved": [],
            "source_refs": [{"filename": "rozlytrek_prescribing.pdf", "page": 2}],
            "legacy_prose": "",
        }
    )
    # Later inflation turn about Medical.pdf must not erase earlier oncology memory.
    delta = {
        "documents": [{"filename": "Medical.pdf"}],
        "findings_by_document": [
            {
                "filename": "Medical.pdf",
                "findings": [{"text": "Lists shared adverse reactions", "page": 4}],
            }
        ],
        "numerical_values": [],
        "exceptions_conditions": [],
        "comparisons": [],
        "conclusions": [],
        "unresolved": [],
        "source_refs": [{"filename": "Medical.pdf", "page": 4}],
        "legacy_prose": "",
    }
    merged = cc.merge_structured_memory(cc.parse_structured_memory(prior_text), delta)
    rendered = cc.format_structured_memory_for_prompt(merged)
    assert "rozlytrek_prescribing.pdf" in rendered
    assert "Labels are not interchangeable" in rendered
    assert "Medical.pdf" in rendered
    assert "NOT verified document evidence" in rendered


def test_prompt_history_banner_rejects_memory_as_evidence():
    text = build_prompt_history(
        [
            {
                "role": "assistant",
                "content": cc.format_structured_memory_for_prompt(
                    {
                        "objective": "Dosing Q&A",
                        "documents": [{"filename": "xolair.pdf"}],
                        "findings_by_document": [],
                        "numerical_values": [
                            {
                                "value": "300",
                                "unit": "mg",
                                "meaning": "label dose",
                                "filename": "xolair.pdf",
                            }
                        ],
                        "exceptions_conditions": [],
                        "comparisons": [],
                        "conclusions": [],
                        "unresolved": [],
                        "source_refs": [],
                        "legacy_prose": "",
                    }
                ),
                "_compacted_memory": True,
            },
            {"role": "user", "content": "What dose for IgE 250?"},
        ],
        recent_limit=4,
    )
    assert "NOT verified source evidence" in text or "NOT verified document evidence" in text
    assert "xolair.pdf" in text


def test_requires_document_evidence_for_qa_followups():
    assert requires_document_evidence(
        "What did we conclude about the first document?"
    )
    assert requires_document_evidence(
        "Compare the two documents we discussed earlier."
    )
    assert requires_document_evidence("What was the dosage mentioned previously?")
    assert requires_document_evidence(
        "What evidence supported our previous conclusion?"
    )
    assert requires_document_evidence(
        "Retrieve the original source for the number we discussed."
    )
    # Pure meta recall should NOT require evidence.
    assert not requires_document_evidence(
        "What was my first question in this conversation?"
    )


def test_evidence_followups_route_to_hybrid_or_document():
    hist = [
        {"role": "user", "content": "Tell me about rozlytrek_prescribing.pdf dosing."},
        {"role": "assistant", "content": "Adult dose is 600 mg once daily."},
        {
            "role": "user",
            "content": "Now compare with lucentis_prescribing.pdf indications.",
        },
        {"role": "assistant", "content": "Lucentis is for retinal conditions."},
    ]
    cases = [
        "What did we conclude about the first document?",
        "Compare the two documents we discussed earlier.",
        "What was the dosage mentioned previously?",
        "What evidence supported our previous conclusion?",
        "Which document contained that exception?",
    ]
    for q in cases:
        intent = classify_query_intent(q, hist, has_attach=False)
        assert intent in {QueryIntent.HYBRID, QueryIntent.DOCUMENT}, (q, intent)


def test_pure_memory_still_skips_rag():
    hist = [
        {"role": "user", "content": "My project is named PersistenceTest."},
        {"role": "assistant", "content": "Got it."},
    ]
    assert (
        classify_query_intent(
            "What is my project name?", hist, has_attach=False
        )
        is QueryIntent.CHAT_MEMORY
    )
    assert (
        classify_query_intent(
            "Summarize everything we discussed so far.", hist, has_attach=False
        )
        is QueryIntent.CHAT_MEMORY
    )


def test_documents_mentioned_in_memory_helper():
    text = cc.serialize_structured_memory(
        {
            "objective": "",
            "documents": [
                {"filename": "rozlytrek_prescribing.pdf"},
                {"filename": "lucentis_prescribing.pdf"},
                {"filename": "01_Vendor_Invoice_Goods_CGST_SGST.pdf"},
            ],
            "findings_by_document": [],
            "numerical_values": [],
            "exceptions_conditions": [],
            "comparisons": [],
            "conclusions": [],
            "unresolved": [],
            "source_refs": [{"filename": "dupixent_fpi.pdf", "page": 1}],
            "legacy_prose": "",
        }
    )
    names = cc.documents_mentioned_in_memory(text)
    # Empty evidence buckets → fall back to documents[] (includes chip noise).
    assert "rozlytrek_prescribing.pdf" in names
    assert "lucentis_prescribing.pdf" in names
    assert "01_Vendor_Invoice_Goods_CGST_SGST.pdf" in names
    # source_refs alone do not expand scope when documents[] already filled it.
    assert "dupixent_fpi.pdf" not in names


def test_document_scope_prefers_evidence_buckets_over_chip_dumps():
    text = cc.serialize_structured_memory(
        {
            "objective": "compare labels",
            "documents": [
                {"filename": "rozlytrek_prescribing.pdf"},
                {"filename": "lucentis_prescribing.pdf"},
                {"filename": "01_Vendor_Invoice_Goods_CGST_SGST.pdf"},
                {"filename": "Research.pdf"},
            ],
            "findings_by_document": [
                {"filename": "rozlytrek_prescribing.pdf", "findings": [{"text": "600 mg"}]}
            ],
            "numerical_values": [
                {
                    "filename": "01_Vendor_Invoice_Goods_CGST_SGST.pdf",
                    "value": "HSN 3004",
                    "meaning": "line code",
                },
                {
                    "filename": "rozlytrek_prescribing.pdf",
                    "value": "600 mg",
                    "meaning": "adult dose",
                },
            ],
            "exceptions_conditions": [],
            "comparisons": [
                {
                    "documents": ["Research.pdf", "Genova AI v1 Review Strengths.pdf"],
                    "claim": "Unrelated paradigms differ",
                    "status": "agreed",
                }
            ],
            "conclusions": [
                {
                    "text": "Unrelated paradigms comparison",
                    "based_on_documents": ["Research.pdf"],
                    "status": "supported",
                }
            ],
            "unresolved": [],
            "source_refs": [],
            "legacy_prose": "",
        }
    )
    # Numerical purpose uses numerical_values only (both evidence-bucket files).
    numerical = cc.document_scope_from_memory(text, purpose="numerical")
    assert "rozlytrek_prescribing.pdf" in numerical["filenames"]
    assert "01_Vendor_Invoice_Goods_CGST_SGST.pdf" in numerical["filenames"]
    assert "Research.pdf" not in numerical["filenames"]

    # Conclusion purpose intersects comparison docs with findings/numbers evidence.
    conclusion_scope = cc.document_scope_from_memory(text, purpose="conclusion")
    assert "rozlytrek_prescribing.pdf" in conclusion_scope["filenames"]
    assert "Research.pdf" not in conclusion_scope["filenames"]

    conclusions = cc.conclusions_from_memory(text)
    assert conclusions
    joined = " ".join(str(c.get("text") or "") for c in conclusions).lower()
    assert "unrelated paradigms" not in joined
    assert "rozlytrek_prescribing.pdf" in joined


def test_deterministic_first_question_uses_db_not_compacted_history():
    from unittest.mock import MagicMock

    from app.services.conversation_memory import resolve_deterministic_memory_answer

    compacted_history = [
        {
            "role": "assistant",
            "content": "[Conversation memory]\n{}",
            "_compacted_memory": True,
        },
        {
            "role": "user",
            "content": "Re-explain boxed warnings as an auditor briefing.",
        },
    ]
    # Without DB → falls back to compacted recent history.
    fallback = resolve_deterministic_memory_answer(
        "What was my first question in this conversation?",
        compacted_history,
    )
    assert fallback is not None
    assert "boxed warnings" in fallback.lower()

    first_row = MagicMock()
    first_row.content = (
        "Summarize the ROZLYTREK prescribing information and identify "
        "its main subject, indications, and active ingredient."
    )
    db = MagicMock()
    db.query.return_value.filter.return_value.order_by.return_value.first.return_value = (
        first_row
    )
    answered = resolve_deterministic_memory_answer(
        "What was my first question in this conversation?",
        compacted_history,
        db=db,
        user_id="u1",
        session_id="s1",
    )
    assert answered is not None
    assert "rozlytrek" in answered.lower()
    assert "boxed warnings" not in answered.lower()
