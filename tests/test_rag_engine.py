"""Retrieval engine tests for chunk-based search."""

import numpy as np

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
