"""Retrieval engine tests for chunk-based search."""

import numpy as np

from assistant.tools import rag_engine
from assistant.tools.rag_engine import RAGEngine


def test_rag_engine_returns_relevant_chunks() -> None:
    """The in-memory vector store should rank the query-matching chunk first."""
    chunks = [
        {"text": "Electronic products have a 30-day return window.", "metadata": {"source": "policy.pdf", "page": 2}},
        {"text": "Shipping is free for orders over $75.", "metadata": {"source": "policy.pdf", "page": 4}},
        {"text": "The office is open from 9am to 5pm.", "metadata": {"source": "policy.pdf", "page": 6}},
    ]
    engine = RAGEngine.from_chunks(chunks, cache_dir=None)
    result = engine.retrieve("return window for electronics", 2)
    assert result
    assert result[0]["metadata"]["source"] == "policy.pdf"
    assert "return" in result[0]["text"].lower()
    assert np.isfinite(np.asarray([item["score"] for item in result], dtype=float)).all()


def test_sessions_share_encoder_but_keep_separate_vector_stores(monkeypatch) -> None:
    """Only model weights are shared; each RAG engine indexes its own session data."""
    created: list[dict[str, object]] = []

    class FakeEmbedding:
        def __init__(self, **kwargs: object) -> None:
            created.append(kwargs)

        def embed(self, documents: list[str], **kwargs: object) -> list[np.ndarray]:
            return [np.ones(4, dtype=np.float32) for _ in documents]

        def query_embed(self, query: str) -> list[np.ndarray]:
            return [np.ones(4, dtype=np.float32)]

    monkeypatch.setattr(rag_engine, "_embedding_model", None)
    monkeypatch.setattr(rag_engine, "TextEmbedding", FakeEmbedding)
    first = RAGEngine.from_chunks([{"text": "first session", "metadata": {"source": "a.pdf"}}])
    second = RAGEngine.from_chunks([{"text": "second session", "metadata": {"source": "b.pdf"}}])

    assert len(created) == 1
    assert created[0]["threads"] == 1
    assert first.retrieve("question", 1)[0]["metadata"]["source"] == "a.pdf"
    assert second.retrieve("question", 1)[0]["metadata"]["source"] == "b.pdf"
