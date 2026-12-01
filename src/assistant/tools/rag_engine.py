"""In-memory cosine-similarity retrieval with FastEmbed CPU embeddings."""

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from fastembed import TextEmbedding

_embedding_lock = threading.Lock()
_embedding_model: TextEmbedding | None = None


@dataclass(frozen=True)
class StoredChunk:
    """Text and source metadata indexed by the in-memory vector store."""

    text: str
    metadata: dict[str, Any]


class VectorStore(Protocol):
    """Minimal replaceable interface for adding and searching document vectors."""

    def add(self, vectors: np.ndarray, chunks: Sequence[StoredChunk]) -> None: ...

    def search(self, vector: np.ndarray, top_k: int) -> list[tuple[StoredChunk, float]]: ...


class NumpyVectorStore:
    """Session-local dense vector store using cosine similarity."""

    def __init__(self) -> None:
        self._vectors: np.ndarray | None = None
        self._chunks: list[StoredChunk] = []

    def add(self, vectors: np.ndarray, chunks: Sequence[StoredChunk]) -> None:
        """Add vectors and matching chunks to the store."""
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError("Each chunk must have exactly one embedding vector.")
        if len(chunks) == 0:
            return
        self._vectors = matrix if self._vectors is None else np.vstack((self._vectors, matrix))
        self._chunks.extend(chunks)

    def search(self, vector: np.ndarray, top_k: int) -> list[tuple[StoredChunk, float]]:
        """Return the closest chunks by cosine similarity."""
        if self._vectors is None or not self._chunks:
            return []
        query = np.asarray(vector, dtype=np.float32).reshape(-1)
        if query.size != self._vectors.shape[1]:
            raise ValueError("Query embedding dimensions do not match the indexed documents.")
        norms = np.linalg.norm(self._vectors, axis=1) * np.linalg.norm(query)
        similarities = np.divide(
            self._vectors @ query,
            norms,
            out=np.zeros(len(self._chunks), dtype=np.float32),
            where=norms != 0,
        )
        indices = np.argsort(similarities)[::-1][:top_k]
        return [(self._chunks[int(i)], float(similarities[i])) for i in indices]


class RAGEngine:
    """Use a process-shared encoder with a session-local vector store."""

    def __init__(self, embedding: TextEmbedding, store: VectorStore) -> None:
        self._embedding = embedding
        self._store = store

    @classmethod
    def from_chunks(
        cls,
        chunks: list[dict[str, Any]],
        *,
        cache_dir: str | None = None,
    ) -> "RAGEngine":
        """Embed all extracted chunks and build an in-memory store."""
        global _embedding_model
        with _embedding_lock:
            if _embedding_model is None:
                _embedding_model = TextEmbedding(
                    model_name="BAAI/bge-small-en-v1.5",
                    cache_dir=cache_dir,
                    threads=1,
                    providers=["CPUExecutionProvider"],
                )
            encoder = _embedding_model
        stored = [
            StoredChunk(text=item["text"], metadata=dict(item["metadata"])) for item in chunks
        ]
        with _embedding_lock:
            vectors = np.asarray(
                list(
                    encoder.embed(
                        [chunk.text for chunk in stored],
                        batch_size=8,
                    )
                ),
                dtype=np.float32,
            )
        store = NumpyVectorStore()
        store.add(vectors, stored)
        return cls(encoder, store)

    def retrieve(self, question: str, top_k: int) -> list[dict[str, Any]]:
        """Embed a query and return the nearest source-attributed chunks."""
        with _embedding_lock:
            vector = np.asarray(
                next(iter(self._embedding.query_embed(question))),
                dtype=np.float32,
            )
        return [
            {"text": chunk.text, "metadata": chunk.metadata, "score": score}
            for chunk, score in self._store.search(vector, top_k)
        ]
