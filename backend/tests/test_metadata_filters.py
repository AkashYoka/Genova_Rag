"""Unit tests for layered metadata filtering (dense + BM25 eligibility)."""
from unittest.mock import MagicMock

import pytest

from app.rag.retrieval import metadata_filters as mf
from app.rag.retrieval import retriever


def test_from_mapping_rejects_security_keys():
    with pytest.raises(ValueError, match="user_id"):
        mf.from_mapping({"user_id": "attacker", "page": 1})


def test_page_number_alias():
    f = mf.from_mapping({"page_number": 5})
    assert f.page == 5
    where = mf.to_chroma_where(f)
    assert where == {"page": {"$eq": 5}}


def test_chroma_where_and_clause():
    f = mf.MetadataFilter(
        document_ids=["doc-a", "doc-b"],
        chunk_types=["table"],
        table_id="t1",
    )
    where = mf.to_chroma_where(f)
    assert where["$and"]
    keys = {list(c.keys())[0] for c in where["$and"]}
    assert keys == {"document_id", "chunk_type", "table_id"}


def test_empty_document_intersection_is_closed():
    security = mf.MetadataFilter(document_ids=["a"], source="security")
    explicit = mf.MetadataFilter(document_ids=["b"], source="explicit")
    merged = mf.merge_filters(security, explicit)
    assert merged.document_ids == []
    assert "document_id_intersection_empty" in merged.notes


def test_chunk_matches_page_and_section_contains():
    chunk = {
        "document_id": "d1",
        "page": 5,
        "page_start": 5,
        "page_end": 5,
        "section": "6.1 Adverse Reactions",
        "chunk_type": "text",
    }
    assert mf.chunk_matches(
        chunk,
        mf.MetadataFilter(page=5, section="Adverse Reactions", section_match="contains"),
    )
    assert not mf.chunk_matches(chunk, mf.MetadataFilter(page=9))
    assert not mf.chunk_matches(
        chunk, mf.MetadataFilter(section="Dosage", section_match="contains")
    )


def test_chunk_matches_table_id_and_type():
    chunk = {
        "document_id": "d1",
        "chunk_type": "table",
        "table_id": "abc_t_p1_i0_xyz",
        "page": 2,
    }
    assert mf.chunk_matches(
        chunk, mf.MetadataFilter(chunk_types=["table"], table_id="abc_t_p1_i0_xyz")
    )
    assert not mf.chunk_matches(
        chunk, mf.MetadataFilter(chunk_types=["text"])
    )


def test_infer_page_filter():
    inferred = mf.infer_filters_from_query("What is mentioned on page 5?")
    assert inferred is not None
    assert inferred.page == 5
    assert inferred.source == "inferred"


def test_infer_table_filter():
    inferred = mf.infer_filters_from_query(
        "Show me the tables containing dosage information."
    )
    assert inferred is not None
    assert inferred.chunk_types == ["table"]


def test_infer_section_filter():
    inferred = mf.infer_filters_from_query(
        "Find information in the Adverse Reactions section."
    )
    assert inferred is not None
    assert inferred.section == "Adverse Reactions"
    assert inferred.section_match == "contains"


def test_infer_skips_general_questions():
    assert mf.infer_filters_from_query("What is the recommended dose?") is None


def test_resolve_prefers_explicit_over_inferred():
    resolved = mf.resolve_filters(
        query="What is mentioned on page 5?",
        explicit={"page": 9},
        infer=True,
    )
    assert resolved.page == 9


def test_resolve_security_intersects_docs():
    resolved = mf.resolve_filters(
        document_ids=["a", "b", "c"],
        authorized_document_ids=["b", "c", "d"],
        infer=False,
    )
    assert resolved.document_ids == ["b", "c"]


def test_bm25_filters_before_topk(monkeypatch, tmp_path):
    """Eligible chunks must win even if a higher-scoring ineligible chunk exists."""
    from app.rag.retrieval import bm25 as bm25_mod

    if bm25_mod.BM25Okapi is None:
        pytest.skip("rank_bm25 not installed")

    chunks = [
        {
            "text": "unrelated table noise dosage dosage dosage",
            "page": 1,
            "chunk_index": 0,
            "chunk_type": "table",
            "section": "Other",
        },
        {
            "text": "adverse reactions mild headache",
            "page": 5,
            "chunk_index": 1,
            "chunk_type": "text",
            "section": "Adverse Reactions",
        },
        {
            "text": "more dosage dosage dosage on page one",
            "page": 1,
            "chunk_index": 2,
            "chunk_type": "text",
            "section": "Dosage",
        },
    ]
    user_id = "user-filter-test"
    doc_id = "doc-filter-test"
    monkeypatch.setattr(
        bm25_mod.settings, "CHROMA_PERSIST_DIR", str(tmp_path), raising=False
    )
    bm25_mod.store_bm25_index(chunks, doc_id, "label.pdf", user_id)

    filt = mf.MetadataFilter(page=5)
    results = bm25_mod.query_bm25(
        "dosage adverse reactions",
        user_id=user_id,
        document_id=doc_id,
        top_k=1,
        filters=filt,
    )
    assert len(results) == 1
    assert results[0]["page"] == 5
    assert results[0]["section"] == "Adverse Reactions"


def test_retrieve_passes_filters_to_both_backends(monkeypatch):
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.all.return_value = []
    monkeypatch.setattr("app.database.SessionLocal", lambda: mock_db)

    monkeypatch.setattr(
        retriever, "transform_query", lambda _q, **_kw: ["tables dosage"]
    )
    monkeypatch.setattr(retriever, "embed_query", lambda q: [0.1, 0.2])
    monkeypatch.setattr(retriever, "get_reranker", lambda: None)
    monkeypatch.setattr(retriever.settings, "USE_HYBRID_SEARCH", True, raising=False)

    captured = {"vector": None, "bm25": None}

    def fake_query_chunks(**kwargs):
        captured["vector"] = kwargs.get("filters")
        return [
            {
                "id": "d1_1",
                "text": "table row",
                "filename": "a.pdf",
                "document_id": "d1",
                "page": 2,
                "chunk_type": "table",
                "score": 0.9,
            }
        ]

    def fake_bm25(**kwargs):
        captured["bm25"] = kwargs.get("filters")
        return [
            {
                "id": "d1_1",
                "text": "table row",
                "filename": "a.pdf",
                "document_id": "d1",
                "page": 2,
                "chunk_type": "table",
                "score": 3.0,
            }
        ]

    monkeypatch.setattr(retriever, "query_chunks", fake_query_chunks)
    monkeypatch.setattr(
        "app.rag.retrieval.bm25.query_bm25", fake_bm25
    )

    out = retriever.retrieve(
        "Show me the tables containing dosage",
        user_id="u1",
        document_id="d1",
        filters={"chunk_type": "table"},
        infer_filters=True,
    )
    assert out
    assert captured["vector"] is not None
    assert captured["bm25"] is not None
    assert captured["vector"].chunk_types == ["table"]
    assert captured["bm25"].chunk_types == ["table"]
    assert all(c.get("document_id") == "d1" for c in out)


def test_retrieve_unauthorized_intersection_returns_empty(monkeypatch):
    monkeypatch.setattr(
        retriever, "transform_query", lambda _q, **_kw: ["hello"]
    )
    called = {"n": 0}

    def boom(**_kwargs):
        called["n"] += 1
        return []

    monkeypatch.setattr(retriever, "query_chunks", boom)
    out = retriever.retrieve(
        "hello",
        user_id="u1",
        document_ids=["doc-a"],
        authorized_document_ids=["doc-b"],
        infer_filters=False,
    )
    assert out == []
    assert called["n"] == 0


def test_rrf_only_sees_eligible_ids():
    vector = [
        {"id": "a", "text": "t", "document_id": "d", "page": 1, "score": 0.9},
    ]
    bm25 = [
        {"id": "a", "text": "t", "document_id": "d", "page": 1, "score": 2.0},
        {"id": "b", "text": "t2", "document_id": "d", "page": 2, "score": 1.0},
    ]
    # Simulate BM25 already filtered to eligible-only (only "a" would match page=1)
    filtered_bm25 = [c for c in bm25 if c["page"] == 1]
    merged = retriever.rrf_merge(vector, filtered_bm25, k=60)
    assert [c["id"] for c in merged] == ["a"]


def test_no_filters_leaves_retrieval_open(monkeypatch):
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.all.return_value = []
    monkeypatch.setattr("app.database.SessionLocal", lambda: mock_db)
    monkeypatch.setattr(retriever, "transform_query", lambda _q, **_kw: ["dose"])
    monkeypatch.setattr(retriever, "embed_query", lambda q: [0.0])
    monkeypatch.setattr(retriever, "get_reranker", lambda: None)
    monkeypatch.setattr(retriever.settings, "USE_HYBRID_SEARCH", False, raising=False)

    def fake_query_chunks(**kwargs):
        assert kwargs.get("filters") is not None
        # Resolved filter should be empty for a general question with no scope.
        f = kwargs["filters"]
        assert f.is_empty() or (
            f.document_ids is None
            and f.page is None
            and not f.chunk_types
            and not f.section
        )
        return [
            {
                "id": "x_0",
                "text": "dose text",
                "filename": "a.pdf",
                "document_id": "x",
                "page": 1,
                "score": 0.5,
            }
        ]

    monkeypatch.setattr(retriever, "query_chunks", fake_query_chunks)
    out = retriever.retrieve("What is the recommended dose?", user_id="u1")
    assert len(out) == 1
