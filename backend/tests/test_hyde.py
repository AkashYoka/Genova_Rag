"""HyDE unit tests — dense uses hypo embedding; BM25 uses original query."""
from unittest.mock import MagicMock

import app.rag.embeddings.embeddings as emb_mod
from app.rag.retrieval import hyde as hyde_mod
from app.rag.retrieval import retriever


def test_hyde_disabled_uses_embed_query(monkeypatch):
    monkeypatch.setattr(hyde_mod, "hyde_enabled", lambda: False)
    monkeypatch.setattr(emb_mod, "embed_query", lambda q: [1.0, 2.0])
    vec, hypo = hyde_mod.dense_embedding_for_query("What is the dose?")
    assert vec == [1.0, 2.0]
    assert hypo is None


def test_hyde_enabled_embeds_document_not_query(monkeypatch):
    monkeypatch.setattr(hyde_mod, "hyde_enabled", lambda: True)
    monkeypatch.setattr(
        hyde_mod,
        "generate_hypothetical_document",
        lambda q: "The recommended dose is 300 mg every 4 weeks for adults.",
    )
    monkeypatch.setattr(
        hyde_mod,
        "embed_hypothetical_document",
        lambda text: [9.0, 8.0, 7.0],
    )
    called = {"query": 0}

    def boom(_q):
        called["query"] += 1
        return [0.0]

    monkeypatch.setattr(emb_mod, "embed_query", boom)
    vec, hypo = hyde_mod.dense_embedding_for_query("What is the dose?")
    assert vec == [9.0, 8.0, 7.0]
    assert "300 mg" in (hypo or "")
    assert called["query"] == 0


def test_hyde_fallback_when_generation_empty(monkeypatch):
    monkeypatch.setattr(hyde_mod, "hyde_enabled", lambda: True)
    monkeypatch.setattr(hyde_mod, "generate_hypothetical_document", lambda q: "")
    monkeypatch.setattr(emb_mod, "embed_query", lambda q: [3.0])
    vec, hypo = hyde_mod.dense_embedding_for_query("dose?")
    assert vec == [3.0]
    assert hypo is None


def test_retrieve_hyde_bm25_uses_original_query(monkeypatch):
    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.all.return_value = []
    monkeypatch.setattr("app.database.SessionLocal", lambda: mock_db)

    monkeypatch.setattr(retriever, "transform_query", lambda _q, **_kw: ["ignored variant"])
    monkeypatch.setattr(retriever, "get_reranker", lambda: None)
    monkeypatch.setattr(retriever.settings, "USE_HYBRID_SEARCH", True, raising=False)
    monkeypatch.setattr("app.rag.retrieval.hyde.hyde_enabled", lambda: True)
    monkeypatch.setattr(
        "app.rag.retrieval.hyde.dense_embedding_for_query",
        lambda q: ([0.5, 0.5], "Hypothetical passage about dosing schedules."),
    )

    captured = {"bm25_query": None, "vector_calls": 0}

    def fake_query_chunks(**kwargs):
        captured["vector_calls"] += 1
        assert kwargs["query_embedding"] == [0.5, 0.5]
        return [
            {
                "id": "d1_1",
                "text": "real chunk from PDF",
                "filename": "label.pdf",
                "document_id": "d1",
                "page": 9,
                "chunk_type": "table",
                "score": 0.8,
            }
        ]

    def fake_bm25(**kwargs):
        captured["bm25_query"] = kwargs.get("query")
        return [
            {
                "id": "d1_1",
                "text": "real chunk from PDF",
                "filename": "label.pdf",
                "document_id": "d1",
                "page": 9,
                "chunk_type": "table",
                "score": 2.0,
            }
        ]

    monkeypatch.setattr(retriever, "query_chunks", fake_query_chunks)
    monkeypatch.setattr("app.rag.retrieval.bm25.query_bm25", fake_bm25)

    question = "According to the schedule table, what dose applies?"
    out = retriever.retrieve(
        question,
        user_id="u1",
        document_id="d1",
        infer_filters=False,
    )

    assert captured["bm25_query"] == question
    assert captured["vector_calls"] == 1
    assert out
    assert all("Hypothetical passage" not in (c.get("text") or "") for c in out)
    assert all(c.get("document_id") == "d1" for c in out)


def test_generate_hypothetical_strips_short_output(monkeypatch):
    class _Msg:
        content = "Nope"

    class _Choice:
        message = _Msg()

    class _Resp:
        choices = [_Choice()]

    class _Client:
        def chat_completion(self, **_kwargs):
            return _Resp()

    monkeypatch.setattr("app.rag.llm.agent.get_llm_client", lambda: _Client())
    monkeypatch.setattr(
        "app.rag.llm.agent.llm_model_for_provider", lambda: "test-model"
    )
    assert hyde_mod.generate_hypothetical_document("dose?") == ""
