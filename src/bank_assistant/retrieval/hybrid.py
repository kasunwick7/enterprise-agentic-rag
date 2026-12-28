"""Hybrid retriever: dense + sparse in parallel → fusion → rerank → evidence with attribution.

Flow for one query::

    clearance ─► namespaces it may read (public, internal, ...)
    query ──┬─► embed ─► dense.query(ns)  for every ns ──┐   all in parallel
            └─► BM25  ─► sparse.query(ns) for every ns ──┤   (asyncio.gather)
                                                         ▼
                              merge ─► fuse (weighted | rrf) ─► authorise ─► rerank ─► top-k

Security: the caller's *clearance* decides which namespaces are queried. It comes from the
authenticated identity, never from the request or the LLM. After retrieval every hit's
``access_level`` is checked again (defense in depth); a hit that should not be there is dropped
and logged as a security event.

Resilience: each failure has a defined fallback, reported in ``diagnostics.degraded`` so the
agent can tell the user that results may be incomplete.

    embedding fails          → sparse-only search
    one index fails          → the other side's results
    some namespaces fail     → results from the rest
    both sides fail          → VectorStoreError
    reranker fails           → fused order
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langsmith import traceable
from pydantic import BaseModel

from bank_assistant.config import RetrievalSettings
from bank_assistant.errors import (
    EmbeddingError,
    InvalidRequestError,
    RerankerError,
    VectorStoreError,
)
from bank_assistant.knowledge.models import AccessLevel
from bank_assistant.logging_setup import get_logger
from bank_assistant.retrieval.bm25 import BM25Encoder
from bank_assistant.retrieval.embeddings import Embedder
from bank_assistant.retrieval.filters import SearchFilters
from bank_assistant.retrieval.fusion import Candidate, fuse, merge
from bank_assistant.retrieval.rerank import Reranker
from bank_assistant.retrieval.vector_index import VectorIndex, VectorMatch

log = get_logger(__name__)

SearchMode = Literal["hybrid", "dense", "sparse"]
MAX_QUERY_CHARS = 2000


class Scores(BaseModel):
    dense: float | None = None
    sparse: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    fused: float
    rerank: float | None = None


class Evidence(BaseModel):
    """One retrieved chunk with everything needed to cite it."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    document_type: str
    department: str
    access_level: AccessLevel
    created_date: str
    page_start: int
    page_end: int
    text: str
    scores: Scores
    quarantined: bool = False  # flagged at ingestion as addressing the model (ADR 009)

    @property
    def citation(self) -> str:
        pages = (
            f"p.{self.page_start}"
            if self.page_start == self.page_end
            else f"pp.{self.page_start}-{self.page_end}"
        )
        return f"{self.doc_id} ({self.section}, {pages})"


class RetrievalDiagnostics(BaseModel):
    """What happened inside the retriever, for the activity panel, logs and traces."""

    mode: SearchMode
    namespaces: list[str]
    filters: dict[str, Any] | None
    dense_candidates: int = 0
    sparse_candidates: int = 0
    fusion: str
    reranked: bool = False
    rerank_model: str | None = None
    dropped_unauthorized: int = 0
    degraded: list[str] = []
    timings_ms: dict[str, float] = {}


class RetrievalResult(BaseModel):
    query: str
    hits: list[Evidence]
    diagnostics: RetrievalDiagnostics

    @property
    def degraded(self) -> bool:
        return bool(self.diagnostics.degraded)


def _trace_outputs(result: RetrievalResult) -> dict[str, Any]:
    """LangSmith renders retriever runs nicely when outputs look like documents."""
    return {
        "documents": [
            {
                "type": "Document",
                "page_content": h.text,
                "metadata": {"citation": h.citation, **h.scores.model_dump()},
            }
            for h in result.hits
        ],
        "diagnostics": result.diagnostics.model_dump(),
    }


class HybridRetriever:
    def __init__(
        self,
        *,
        dense: VectorIndex,
        sparse: VectorIndex,
        embedder: Embedder,
        bm25: BM25Encoder,
        reranker: Reranker | None,
        settings: RetrievalSettings,
    ) -> None:
        self.dense = dense
        self.sparse = sparse
        self.embedder = embedder
        self.bm25 = bm25
        self.reranker = reranker
        self.settings = settings
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()

    @traceable(run_type="retriever", name="hybrid_search", process_outputs=_trace_outputs)
    async def search(
        self,
        query: str,
        *,
        clearance: AccessLevel,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
        mode: SearchMode = "hybrid",
        rerank: bool | None = None,
    ) -> RetrievalResult:
        query = query.strip()
        if not query or len(query) > MAX_QUERY_CHARS:
            raise InvalidRequestError(f"query must be 1-{MAX_QUERY_CHARS} characters")
        cfg = self.settings
        started = time.perf_counter()
        namespaces = [level.value for level in clearance.readable_levels()]
        pinecone_filter = filters.to_pinecone() if filters else None
        diag = RetrievalDiagnostics(
            mode=mode,
            namespaces=namespaces,
            filters=pinecone_filter,
            fusion=cfg.fusion if mode == "hybrid" else mode,
        )

        dense, sparse = await asyncio.gather(
            self._dense_side(query, namespaces, pinecone_filter, diag)
            if mode != "sparse"
            else _none(),
            self._sparse_side(query, namespaces, pinecone_filter, diag)
            if mode != "dense"
            else _none(),
        )
        if dense is None and sparse is None:
            raise VectorStoreError(
                f"all retrieval paths failed: {diag.degraded}",
                user_message="Document search is temporarily unavailable.",
            )
        diag.dense_candidates, diag.sparse_candidates = len(dense or []), len(sparse or [])

        t = time.perf_counter()
        alpha = {"dense": 1.0, "sparse": 0.0}.get(mode, cfg.alpha)
        ranked = fuse(merge(dense or [], sparse or []), cfg.fusion, alpha, cfg.rrf_k)
        ranked = self._authorise(ranked, clearance, set(namespaces), diag)
        diag.timings_ms["fusion"] = _ms(t)

        if (rerank if rerank is not None else cfg.rerank_enabled) and self.reranker and ranked:
            ranked = await self._rerank(query, ranked, diag)

        hits = [_to_evidence(c) for c in ranked[: top_k or cfg.top_k]]
        diag.timings_ms["total"] = _ms(started)
        log.info(
            "retrieval_done",
            mode=mode,
            hits=len(hits),
            namespaces=namespaces,
            degraded=diag.degraded,
            reranked=diag.reranked,
            ms=diag.timings_ms["total"],
        )
        return RetrievalResult(query=query, hits=hits, diagnostics=diag)

    # --- the two retrieval paths ---------------------------------------------------------------

    async def _dense_side(
        self,
        query: str,
        namespaces: list[str],
        flt: dict[str, Any] | None,
        diag: RetrievalDiagnostics,
    ) -> list[VectorMatch] | None:
        t = time.perf_counter()
        try:
            vector = await self._embed_query(query)
        except EmbeddingError:
            diag.degraded.append("embedding unavailable: semantic search skipped")
            return None
        diag.timings_ms["embed"] = _ms(t)

        t = time.perf_counter()
        matches = await self._query_namespaces(
            "dense",
            namespaces,
            lambda ns: self.dense.query(
                namespace=ns, top_k=self.settings.dense_candidates, vector=vector, filter=flt
            ),
            diag,
        )
        diag.timings_ms["dense"] = _ms(t)
        return matches

    async def _sparse_side(
        self,
        query: str,
        namespaces: list[str],
        flt: dict[str, Any] | None,
        diag: RetrievalDiagnostics,
    ) -> list[VectorMatch] | None:
        sparse_query = self.bm25.encode_query(query)
        if not sparse_query:
            return []  # only stopwords / unknown tokens: nothing to match, not a failure
        t = time.perf_counter()
        matches = await self._query_namespaces(
            "sparse",
            namespaces,
            lambda ns: self.sparse.query(
                namespace=ns, top_k=self.settings.sparse_candidates, sparse=sparse_query, filter=flt
            ),
            diag,
        )
        diag.timings_ms["sparse"] = _ms(t)
        return matches

    async def _query_namespaces(
        self,
        side: str,
        namespaces: list[str],
        run: Callable[[str], Awaitable[list[VectorMatch]]],
        diag: RetrievalDiagnostics,
    ) -> list[VectorMatch] | None:
        """Query every namespace in parallel; tolerate partial failure, report it."""
        results = await asyncio.gather(*(run(ns) for ns in namespaces), return_exceptions=True)
        matches: list[VectorMatch] = []
        failed: list[str] = []
        for ns, result in zip(namespaces, results, strict=True):
            if isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result  # CancelledError, KeyboardInterrupt: never swallow
                log.warning("namespace_query_failed", side=side, namespace=ns, error=repr(result))
                failed.append(ns)
            else:
                matches.extend(result)
        if failed and len(failed) == len(namespaces):
            diag.degraded.append(f"{side} index unavailable")
            return None
        if failed:
            diag.degraded.append(f"{side} search incomplete: namespaces {failed} failed")
        # Scores from one index are comparable across its namespaces, so one global sort works.
        return sorted(matches, key=lambda m: m.score, reverse=True)

    async def _embed_query(self, query: str) -> list[float]:
        cached = self._query_cache.get(query)
        if cached is not None:
            self._query_cache.move_to_end(query)
            return cached
        vector = await self.embedder.embed_query(query)
        if self.settings.query_cache_size:
            self._query_cache[query] = vector
            if len(self._query_cache) > self.settings.query_cache_size:
                self._query_cache.popitem(last=False)  # evict least recently used
        return vector

    # --- post-processing ----------------------------------------------------------------------

    def _authorise(
        self,
        ranked: list[Candidate],
        clearance: AccessLevel,
        namespaces: set[str],
        diag: RetrievalDiagnostics,
    ) -> list[Candidate]:
        allowed: list[Candidate] = []
        for c in ranked:
            level = c.metadata.get("access_level")
            if (
                c.namespace in namespaces
                and level in namespaces
                and clearance.allows(AccessLevel(level))
            ):
                allowed.append(c)
            else:
                diag.dropped_unauthorized += 1
                log.error(
                    "security_unauthorised_hit_dropped",
                    chunk_id=c.id,
                    namespace=c.namespace,
                    access_level=level,
                    clearance=clearance.value,
                )
        return allowed

    async def _rerank(
        self, query: str, ranked: list[Candidate], diag: RetrievalDiagnostics
    ) -> list[Candidate]:
        assert self.reranker is not None  # noqa: S101 - guarded by caller
        pool = ranked[: self.settings.rerank_candidates]
        t = time.perf_counter()
        try:
            scores = await self.reranker.rerank(
                query, [str(c.metadata.get("text", "")) for c in pool], top_n=len(pool)
            )
        except RerankerError:
            diag.degraded.append("reranker unavailable: using fused ranking")
            return ranked
        finally:
            diag.timings_ms["rerank"] = _ms(t)
        for s in scores:
            pool[s.index].rerank = s.score
        diag.reranked, diag.rerank_model = True, self.reranker.model_id
        return sorted(pool, key=lambda c: (-(c.rerank or 0.0), -c.fused, c.id))


def _to_evidence(c: Candidate) -> Evidence:
    m = c.metadata
    return Evidence(
        chunk_id=c.id,
        doc_id=str(m.get("doc_id", c.id.split("#")[0])),
        title=str(m.get("title", "")),
        section=str(m.get("section", "")),
        document_type=str(m.get("document_type", "")),
        department=str(m.get("department", "")),
        access_level=AccessLevel(m.get("access_level", c.namespace)),
        created_date=str(m.get("created_date", "")),
        page_start=int(m.get("page_start", 1)),
        page_end=int(m.get("page_end", 1)),
        text=str(m.get("text", "")),
        quarantined=bool(m.get("quarantined", False)),
        scores=Scores(
            dense=c.dense,
            sparse=c.sparse,
            dense_rank=c.dense_rank,
            sparse_rank=c.sparse_rank,
            fused=round(c.fused, 6),
            rerank=c.rerank,
        ),
    )


async def _none() -> None:
    return None


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
