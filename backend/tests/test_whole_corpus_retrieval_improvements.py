"""Offline before/after checks for whole-corpus retrieval improvements.

These tests do not call Bedrock/Chroma. They quantify the calibrated behaviors
we changed (BM25 cross-doc normalize, rewrite threshold, diversify, TOP_K).
"""
from __future__ import annotations

from app.config import get_settings
from app.rag.evaluation.retrieval_metrics import evaluate_ranked_list, recall_at_k
from app.rag.retrieval import bm25 as bm25_mod
from app.rag.retrieval import retriever as retriever_mod


def test_top_k_retrieval_default_raised_for_corpus_recall():
    settings = get_settings()
    assert int(settings.TOP_K_RETRIEVAL) >= 40
    assert int(settings.TOP_K_RERANK) == 8


def test_rewrite_threshold_below_single_list_rrf_top1():
    """Single-list RRF rank-1 ≈ 1/61 ≈ 0.0164 must NOT trip rewrite."""
    settings = get_settings()
    threshold = float(settings.TABLE_RAG_REWRITE_FALLBACK_THRESHOLD)
    single_list_top1 = 1.0 / (60 + 1)
    assert threshold < single_list_top1
    assert threshold <= 0.0145


def test_bm25_cross_doc_normalization_before_vs_after():
    """Raw per-doc IDF bias buries the true hit under another doc's tail."""
    # Doc A: long/repetitive → inflated raw BM25 noise fills global top-k
    doc_a = [
        {"id": "a_1", "document_id": "a", "text": "noise", "score": 12.0},
        {"id": "a_2", "document_id": "a", "text": "noise2", "score": 8.0},
        {"id": "a_3", "document_id": "a", "text": "noise3", "score": 7.0},
    ]
    # Doc B: true answer, lower raw score due to different IDF regime
    doc_b = [
        {"id": "b_1", "document_id": "b", "text": "correct dose 150 mg", "score": 3.0},
    ]

    before = sorted(doc_a + doc_b, key=lambda x: x["score"], reverse=True)[:2]
    assert [c["id"] for c in before] == ["a_1", "a_2"]  # gold missing from top-2

    after = bm25_mod._merge_cross_doc_bm25([doc_a, doc_b], top_k=2)
    after_ids = [c["id"] for c in after]
    assert "b_1" in after_ids  # gold enters the BM25 pool that feeds RRF
    assert after[0]["score"] == 1.0

    before_recall = recall_at_k([c["id"] for c in before], ["b_1"], k=2)
    after_recall = recall_at_k(after_ids, ["b_1"], k=2)
    assert before_recall == 0.0
    assert after_recall == 1.0


def test_bm25_tokenize_drops_stopwords_keeps_dose_tokens():
    tokens = bm25_mod.tokenize(
        "What is the dose for the patient according to the schedule table?"
    )
    assert "the" not in tokens
    assert "for" not in tokens
    assert "dose" in tokens
    assert "schedule" in tokens
    assert "table" in tokens


def test_diversify_cross_doc_removes_near_duplicates_and_caps_per_doc():
    chunks = [
        {
            "id": "d1_1",
            "document_id": "d1",
            "score": 0.9,
            "text": "Store refrigerated at 2 to 8 C. Do not freeze. Protect from light.",
        },
        {
            "id": "d2_1",
            "document_id": "d2",
            "score": 0.85,
            "text": "Store refrigerated at 2 to 8 C. Do not freeze. Protect from light.",
        },
        {
            "id": "d1_2",
            "document_id": "d1",
            "score": 0.8,
            "text": "Recommended dose is 150 mg every 4 weeks.",
        },
        {
            "id": "d1_3",
            "document_id": "d1",
            "score": 0.75,
            "text": "Another dosing note for adults.",
        },
        {
            "id": "d1_4",
            "document_id": "d1",
            "score": 0.7,
            "text": "Yet another chunk from same label.",
        },
        {
            "id": "d3_1",
            "document_id": "d3",
            "score": 0.65,
            "text": "Indication: allergic asthma in patients 12 years and older.",
        },
    ]
    selected = retriever_mod._diversify_cross_doc(
        chunks,
        final_k=3,
        max_per_document=2,
        dedupe_chars=160,
        enabled=True,
    )
    ids = [c["id"] for c in selected]
    assert "d1_1" in ids
    assert "d2_1" not in ids  # near-duplicate dropped
    assert sum(1 for i in ids if i.startswith("d1_")) <= 2
    assert "d3_1" in ids
    assert len(selected) == 3


def test_multi_attach_fair_merge_max_docs_default():
    settings = get_settings()
    assert int(settings.MULTI_ATTACH_FAIR_MERGE_MAX_DOCS) == 20


def test_retrieval_metrics_bundle():
    ranked = ["c1", "x", "c2", "y", "c3"]
    metrics = evaluate_ranked_list(ranked, ["c1", "c2", "c3"], ks=(5, 10, 20))
    assert metrics["recall@5"] == 1.0
    assert metrics["precision@5"] == 0.6
    assert metrics["mrr"] == 1.0
    assert metrics["ndcg@10"] is not None
