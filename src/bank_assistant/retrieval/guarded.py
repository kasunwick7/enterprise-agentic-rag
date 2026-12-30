"""Retrieval adapters behind breakers, timeouts and fault injection (ADR 010).

Each wrapper keeps its adapter's interface and raises the error type ``HybridRetriever`` already
handles, so every existing fallback applies unchanged: dense down → sparse only, embedding down
→ semantic search skipped, reranker down → fused order. What changes is the *cost* of an
outage: once a breaker opens, the failing side is skipped instantly instead of after its
timeout and retries on every query.

Only the query path is wrapped. Ingestion (upsert, delete) talks to the raw adapters: a batch
job should see the real error, not a paused circuit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from bank_assistant.errors import AppError, EmbeddingError, RerankerError, VectorStoreError
from bank_assistant.resilience.guard import Dependency, Resilience
from bank_assistant.retrieval.bm25 import SparseVector
from bank_assistant.retrieval.embeddings import Embedder
from bank_assistant.retrieval.rerank import Reranker, RerankScore
from bank_assistant.retrieval.vector_index import VectorIndex, VectorMatch, VectorRecord


class GuardedIndex:
    def __init__(self, inner: VectorIndex, dep: Dependency) -> None:
        self.inner = inner
        self.dep = dep
        self.name = inner.name

    async def query(
        self,
        *,
        namespace: str,
        top_k: int,
        vector: list[float] | None = None,
        sparse: SparseVector | None = None,
        filter: Mapping[str, Any] | None = None,
    ) -> list[VectorMatch]:
        return await self.dep.call(
            lambda: self.inner.query(
                namespace=namespace, top_k=top_k, vector=vector, sparse=sparse, filter=filter
            )
        )

    async def upsert(self, records: Sequence[VectorRecord], namespace: str) -> None:
        await self.inner.upsert(records, namespace)

    async def list_ids(self, prefix: str, namespace: str) -> list[str]:
        return await self.inner.list_ids(prefix, namespace)

    async def delete(self, ids: Sequence[str], namespace: str) -> None:
        await self.inner.delete(ids, namespace)

    async def namespace_counts(self) -> dict[str, int]:
        return await self.inner.namespace_counts()


class GuardedEmbedder:
    def __init__(self, inner: Embedder, dep: Dependency) -> None:
        self.inner = inner
        self.dep = dep
        self.model_id = inner.model_id
        self.dimensions = inner.dimensions

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self.inner.embed_documents(texts)  # ingestion: unguarded

    async def embed_query(self, text: str) -> list[float]:
        return await self.dep.call(lambda: self.inner.embed_query(text))


class GuardedReranker:
    def __init__(self, inner: Reranker, dep: Dependency) -> None:
        self.inner = inner
        self.dep = dep
        self.model_id = inner.model_id

    async def rerank(self, query: str, documents: Sequence[str], top_n: int) -> list[RerankScore]:
        try:
            return await self.dep.call(lambda: self.inner.rerank(query, documents, top_n))
        except RerankerError:
            raise
        except Exception as exc:  # the retriever's fallback only catches RerankerError
            raise RerankerError(f"reranker failed: {type(exc).__name__}") from exc


def guard_retrieval(
    resilience: Resilience,
    *,
    dense: VectorIndex,
    sparse: VectorIndex,
    embedder: Embedder,
    reranker: Reranker | None,
    index_timeout_s: float,
    embed_timeout_s: float,
    rerank_timeout_s: float,
) -> tuple[GuardedIndex, GuardedIndex, GuardedEmbedder, GuardedReranker | None]:
    def dep(name: str, error: type[AppError], timeout_s: float, label: str) -> Dependency:
        return resilience.dependency(f"retrieval.{name}", error, timeout_s=timeout_s, label=label)

    index_dep = "dense", VectorStoreError, index_timeout_s, "dense index"
    return (
        GuardedIndex(dense, dep(*index_dep)),
        GuardedIndex(sparse, dep("sparse", VectorStoreError, index_timeout_s, "sparse index")),
        GuardedEmbedder(embedder, dep("embedding", EmbeddingError, embed_timeout_s, "embedding")),
        GuardedReranker(reranker, dep("reranker", RerankerError, rerank_timeout_s, "reranker"))
        if reranker is not None
        else None,
    )
