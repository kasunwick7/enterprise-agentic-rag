"""HybridRetriever against in-memory indexes: access control, fusion, rerank, degradation."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from bank_assistant.config import RetrievalSettings
from bank_assistant.errors import (
    EmbeddingError,
    InvalidRequestError,
    RerankerError,
    VectorStoreError,
)
from bank_assistant.knowledge.models import AccessLevel
from bank_assistant.retrieval.bm25 import BM25Encoder
from bank_assistant.retrieval.filters import SearchFilters
from bank_assistant.retrieval.hybrid import HybridRetriever
from bank_assistant.retrieval.rerank import RerankScore
from bank_assistant.retrieval.vector_index import InMemoryIndex, VectorRecord

VOCAB = ["pool", "certificate", "fraud", "card", "complaint"]

DOCS = [  # (chunk id, namespace, created_ts, text)
    ("INC-A#000", "internal", 100, "payment gateway connection pool exhausted on salary day"),
    ("INC-B#000", "internal", 200, "northgate certificate expired, instant payments failed"),
    ("RBK-C#000", "internal", 300, "runbook for pool exhaustion: check pool utilisation"),
    ("PRD-D#000", "confidential", 300, "fraud scoring fail closed above 10000"),
    ("POL-E#000", "public", 50, "customer complaint response within 14 days"),
]


def embed(text: str) -> list[float]:
    """Toy embedding: one dimension per vocabulary word, plus a bias so no vector is zero."""
    return [float(word in text.lower()) for word in VOCAB] + [0.1]


class FakeEmbedder:
    model_id = "fake"
    dimensions = len(VOCAB) + 1

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.query_calls = 0

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [embed(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        if self.fail:
            raise EmbeddingError("embedding service down")
        return embed(text)


class FakeReranker:
    model_id = "fake-rerank"

    def __init__(self, prefer: str | None = None, fail: bool = False) -> None:
        self.prefer, self.fail = prefer, fail

    async def rerank(self, query: str, documents: Sequence[str], top_n: int) -> list[RerankScore]:
        if self.fail:
            raise RerankerError("rerank down")
        return [
            RerankScore(i, 1.0 if self.prefer and self.prefer in d else 0.1)
            for i, d in enumerate(documents)
        ]


class BrokenIndex(InMemoryIndex):
    def __init__(self, broken_namespaces: set[str] | None = None) -> None:
        super().__init__("broken")
        self.broken = broken_namespaces

    async def query(self, **kwargs):  # type: ignore[no-untyped-def, override]
        if self.broken is None or kwargs["namespace"] in self.broken:
            raise ConnectionError("pinecone unreachable")
        return await super().query(**kwargs)


async def build(
    *,
    dense: InMemoryIndex | None = None,
    sparse: InMemoryIndex | None = None,
    embedder: FakeEmbedder | None = None,
    reranker: FakeReranker | None = None,
) -> HybridRetriever:
    dense = dense if dense is not None else InMemoryIndex("dense")
    sparse = sparse if sparse is not None else InMemoryIndex("sparse")
    bm25 = BM25Encoder().fit(text for *_, text in DOCS)
    for chunk_id, ns, ts, text in DOCS:
        meta = {
            "doc_id": chunk_id.split("#")[0],
            "access_level": ns,
            "created_ts": ts,
            "text": text,
        }
        await dense.upsert([VectorRecord(chunk_id, meta, values=embed(text))], ns)
        await sparse.upsert([VectorRecord(chunk_id, meta, sparse=bm25.encode_document(text))], ns)
    return HybridRetriever(
        dense=dense,
        sparse=sparse,
        embedder=embedder or FakeEmbedder(),
        bm25=bm25,
        reranker=reranker,
        settings=RetrievalSettings(top_k=3),
    )


async def test_hybrid_finds_relevant_chunks_with_both_scores() -> None:
    result = await (await build()).search("pool exhausted", clearance=AccessLevel.INTERNAL)
    assert result.hits[0].doc_id in {"INC-A", "RBK-C"}
    top = result.hits[0].scores
    assert top.dense is not None
    assert top.sparse is not None
    assert result.diagnostics.namespaces == ["public", "internal"]
    assert not result.degraded


async def test_clearance_limits_namespaces() -> None:
    retriever = await build()
    internal = await retriever.search("fraud scoring fail closed", clearance=AccessLevel.INTERNAL)
    assert "PRD-D" not in {h.doc_id for h in internal.hits}
    confidential = await retriever.search(
        "fraud scoring fail closed", clearance=AccessLevel.CONFIDENTIAL
    )
    assert confidential.hits[0].doc_id == "PRD-D"


async def test_misfiled_chunk_is_dropped_by_defense_in_depth() -> None:
    dense = InMemoryIndex("dense")
    retriever = await build(dense=dense)
    # Simulate an ingestion bug: a confidential chunk stored in the internal namespace.
    meta = {"doc_id": "LEAK", "access_level": "confidential", "text": "pool secret"}
    await dense.upsert([VectorRecord("LEAK#000", meta, values=embed("pool"))], "internal")
    result = await retriever.search("pool", clearance=AccessLevel.INTERNAL)
    assert "LEAK" not in {h.doc_id for h in result.hits}
    assert result.diagnostics.dropped_unauthorized == 1


async def test_filters_are_applied() -> None:
    result = await (await build()).search(
        "pool", clearance=AccessLevel.INTERNAL, filters=SearchFilters(doc_ids=["RBK-C"])
    )
    assert {h.doc_id for h in result.hits} == {"RBK-C"}


async def test_reranker_reorders_and_is_reported() -> None:
    retriever = await build(reranker=FakeReranker(prefer="runbook"))
    result = await retriever.search("pool exhausted", clearance=AccessLevel.INTERNAL)
    assert result.hits[0].doc_id == "RBK-C"
    assert result.hits[0].scores.rerank == 1.0
    assert result.diagnostics.reranked


async def test_reranker_failure_falls_back_to_fused_order() -> None:
    result = await (await build(reranker=FakeReranker(fail=True))).search(
        "pool exhausted", clearance=AccessLevel.INTERNAL
    )
    assert result.hits
    assert not result.diagnostics.reranked
    assert "reranker unavailable" in result.diagnostics.degraded[0]


async def test_embedding_failure_degrades_to_keyword_search() -> None:
    result = await (await build(embedder=FakeEmbedder(fail=True))).search(
        "certificate expired", clearance=AccessLevel.INTERNAL
    )
    assert result.hits[0].doc_id == "INC-B"
    assert result.hits[0].scores.dense is None
    assert "semantic search skipped" in result.diagnostics.degraded[0]


async def test_partial_namespace_failure_is_reported() -> None:
    retriever = await build(dense=BrokenIndex({"public"}))
    result = await retriever.search("pool", clearance=AccessLevel.INTERNAL)
    assert result.hits
    assert "dense search incomplete" in result.diagnostics.degraded[0]


async def test_both_paths_down_raises_vector_store_error() -> None:
    retriever = await build(dense=BrokenIndex(), sparse=BrokenIndex())
    with pytest.raises(VectorStoreError) as info:
        await retriever.search("pool", clearance=AccessLevel.INTERNAL)
    assert info.value.user_message == "Document search is temporarily unavailable."


async def test_query_embeddings_are_cached() -> None:
    embedder = FakeEmbedder()
    retriever = await build(embedder=embedder)
    await retriever.search("pool", clearance=AccessLevel.INTERNAL)
    await retriever.search("pool", clearance=AccessLevel.INTERNAL)
    assert embedder.query_calls == 1


@pytest.mark.parametrize("query", ["", "   ", "x" * 2001])
async def test_invalid_queries_are_rejected(query: str) -> None:
    with pytest.raises(InvalidRequestError):
        await (await build()).search(query, clearance=AccessLevel.INTERNAL)
