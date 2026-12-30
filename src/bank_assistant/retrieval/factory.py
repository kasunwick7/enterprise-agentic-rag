"""Wiring: build a HybridRetriever from settings and open Pinecone indexes."""

from __future__ import annotations

from bank_assistant.config import Settings
from bank_assistant.errors import ConfigurationError
from bank_assistant.resilience.guard import Resilience
from bank_assistant.retrieval.bm25 import BM25Encoder
from bank_assistant.retrieval.embeddings import Embedder, build_embedder
from bank_assistant.retrieval.guarded import guard_retrieval
from bank_assistant.retrieval.hybrid import HybridRetriever
from bank_assistant.retrieval.rerank import PineconeReranker, Reranker
from bank_assistant.retrieval.vector_index import PineconeIndexes, VectorIndex


def load_bm25(settings: Settings) -> BM25Encoder:
    path = settings.ingestion.bm25_stats_path
    if not path.exists():
        raise ConfigurationError(
            f"BM25 statistics not found at {path}; run `uv run bank-ingest` first"
        )
    return BM25Encoder.load(path)


def build_retriever(
    settings: Settings,
    indexes: PineconeIndexes,
    *,
    embedder: Embedder | None = None,
    resilience: Resilience | None = None,
) -> HybridRetriever:
    if indexes.dense is None or indexes.sparse is None:
        raise ConfigurationError("Pinecone indexes are not open")
    cfg = settings.retrieval
    reranker = (
        PineconeReranker(indexes.client.inference, cfg.rerank_model, cfg.rerank_timeout_s)
        if cfg.rerank_enabled
        else None
    )
    dense: VectorIndex = indexes.dense
    sparse: VectorIndex = indexes.sparse
    embed: Embedder = embedder or build_embedder(settings)
    rerank: Reranker | None = reranker
    if resilience is not None:
        dense, sparse, embed, rerank = guard_retrieval(
            resilience,
            dense=dense,
            sparse=sparse,
            embedder=embed,
            reranker=rerank,
            # An outer bound above the adapters' own per-attempt timeouts and retries.
            index_timeout_s=settings.pinecone.timeout_s * 1.5,
            embed_timeout_s=settings.embedding.timeout_s,
            rerank_timeout_s=cfg.rerank_timeout_s * 1.5,
        )
    return HybridRetriever(
        dense=dense,
        sparse=sparse,
        embedder=embed,
        bm25=load_bm25(settings),
        reranker=rerank,
        settings=cfg,
    )


def open_indexes(settings: Settings) -> PineconeIndexes:
    if settings.pinecone_api_key is None:
        raise ConfigurationError("PINECONE_API_KEY is required")
    return PineconeIndexes(
        api_key=settings.pinecone_api_key.get_secret_value(),
        settings=settings.pinecone,
        dense_dimensions=settings.embedding.dimensions,
    )
