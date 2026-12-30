"""Reranking: a second, more precise relevance pass over the top fused candidates.

Bi-encoder vs cross-encoder:
- The **embedding model** (bi-encoder) encodes the query and each chunk *separately*; similarity
  is a cheap vector comparison. That is what makes searching millions of chunks fast, but the
  model never sees query and chunk together.
- A **reranker** (cross-encoder) reads the query and one chunk *together* and outputs a relevance
  score. Much more accurate (it can notice that "INC-2026-0015 action items" needs *that*
  incident's action items, not any action items), but one model call per pair, so it is only
  affordable on a short list.

Hence the pipeline: cheap recall (dense + sparse, ~20 each) → fusion → precise rerank of the
top ~20 → final top-k. If the reranker is unavailable, the fused order is still a good answer:
the retriever degrades instead of failing (ADR 010).
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from bank_assistant.errors import RerankerError
from bank_assistant.logging_setup import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class RerankScore:
    index: int  # position in the input list
    score: float


class Reranker(Protocol):
    model_id: str

    async def rerank(
        self, query: str, documents: Sequence[str], top_n: int
    ) -> list[RerankScore]: ...


class PineconeReranker:
    """Pinecone-hosted reranking models (bge-reranker-v2-m3, cohere-rerank-3.5, ...)."""

    def __init__(self, inference: Any, model: str, timeout_s: float = 10.0) -> None:
        self._inference = inference  # PineconeAsyncio().inference
        self.model_id = model
        self._timeout = timeout_s

    async def rerank(self, query: str, documents: Sequence[str], top_n: int) -> list[RerankScore]:
        if not documents:
            return []
        try:
            async with asyncio.timeout(self._timeout):
                result = await self._inference.rerank(
                    model=self.model_id,
                    query=query,
                    documents=list(documents),
                    top_n=min(top_n, len(documents)),
                    return_documents=False,
                    # Truncate over-long passages instead of failing the whole request.
                    parameters={"truncate": "END"},
                )
        except Exception as exc:
            log.warning("rerank_failed", model=self.model_id, error=repr(exc))
            raise RerankerError(f"rerank with {self.model_id} failed: {exc!r}") from exc
        return [RerankScore(d.index, float(d.score)) for d in result.data]
