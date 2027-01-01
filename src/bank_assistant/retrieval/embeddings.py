"""Dense embeddings behind a small port, provider-agnostic like the LLM layer.

Two ideas worth knowing:

**Asymmetric embeddings.** Some models embed questions and documents differently. Gemini takes
a ``task_type`` (``RETRIEVAL_QUERY`` vs ``RETRIEVAL_DOCUMENT``). A question ("why do payments
fail?") and the passage that answers it don't look alike, and the task hint moves them closer in
vector space. Providers without the concept (OpenAI) just embed both the same way, so the
provider-specific keyword arguments live in one registry.

**Batching + bounded concurrency.** Embedding 75 chunks one by one is 75 round trips; batches
of 50 make it 2. Several batches can run in parallel, but a semaphore caps it so a free-tier
quota isn't blown in one burst.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from langchain_core.embeddings import Embeddings

from bank_assistant.config import EmbeddingSettings, Settings
from bank_assistant.errors import ConfigurationError, EmbeddingError
from bank_assistant.logging_setup import get_logger
from bank_assistant.resilience import retrying

log = get_logger(__name__)


class Embedder(Protocol):
    model_id: str
    dimensions: int

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


@dataclass
class LangChainEmbedder:
    """Adapts any LangChain ``Embeddings`` to our :class:`Embedder` port."""

    embeddings: Embeddings
    model_id: str
    dimensions: int
    batch_size: int = 50
    max_concurrency: int = 2
    timeout_s: float = 60.0
    document_kwargs: dict[str, Any] = field(default_factory=dict)
    query_kwargs: dict[str, Any] = field(default_factory=dict)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        semaphore = asyncio.Semaphore(self.max_concurrency)
        batches = [
            list(texts[i : i + self.batch_size]) for i in range(0, len(texts), self.batch_size)
        ]

        async def run(batch: list[str]) -> list[list[float]]:
            async with semaphore:
                return await self._call(
                    self.embeddings.aembed_documents, batch, **self.document_kwargs
                )

        # gather keeps result order equal to input order, whatever order batches finish in.
        results = await asyncio.gather(*(run(b) for b in batches))
        vectors = [vector for batch in results for vector in batch]
        self._check(vectors, expected=len(texts))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        vector: list[float] = await self._call(
            self.embeddings.aembed_query, text, **self.query_kwargs
        )
        self._check([vector], expected=1)
        return vector

    async def _call[R](self, fn: Callable[..., Awaitable[R]], payload: Any, **kwargs: Any) -> R:
        try:
            async for attempt in retrying():
                with attempt:
                    async with asyncio.timeout(self.timeout_s):
                        return await fn(payload, **kwargs)
        except Exception as exc:
            log.warning("embedding_failed", model=self.model_id, error=repr(exc))
            raise EmbeddingError(f"embedding call to {self.model_id} failed: {exc!r}") from exc
        raise AssertionError("unreachable")  # retrying() always returns or raises

    def _check(self, vectors: list[list[float]], expected: int) -> None:
        if len(vectors) != expected or any(len(v) != self.dimensions for v in vectors):
            raise EmbeddingError(
                f"{self.model_id} returned {len(vectors)} vectors of unexpected size "
                f"(expected {expected} x {self.dimensions})"
            )


def build_embedder(settings: Settings) -> Embedder:
    cfg: EmbeddingSettings = settings.embedding

    def make(embeddings: Embeddings, **task_kwargs: dict[str, Any]) -> LangChainEmbedder:
        return LangChainEmbedder(
            embeddings=embeddings,
            model_id=cfg.model,
            dimensions=cfg.dimensions,
            batch_size=cfg.batch_size,
            max_concurrency=cfg.max_concurrency,
            timeout_s=cfg.timeout_s,
            **task_kwargs,
        )

    if cfg.provider == "google_genai":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        if settings.google_api_key is None:
            raise ConfigurationError("embeddings need GOOGLE_API_KEY")
        return make(
            GoogleGenerativeAIEmbeddings(
                model=cfg.name,
                google_api_key=settings.google_api_key,
                output_dimensionality=cfg.dimensions,
            ),
            document_kwargs={"task_type": "RETRIEVAL_DOCUMENT"},
            query_kwargs={"task_type": "RETRIEVAL_QUERY"},
        )
    if cfg.provider == "openai":
        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError as exc:
            raise ConfigurationError("install with `uv sync --extra openai`") from exc
        if settings.openai_api_key is None:
            raise ConfigurationError("embeddings need OPENAI_API_KEY")
        return make(
            OpenAIEmbeddings(
                model=cfg.name,
                openai_api_key=settings.openai_api_key,
                dimensions=cfg.dimensions,
            )
        )
    if cfg.provider == "ollama":
        try:
            from langchain_ollama import OllamaEmbeddings
        except ImportError as exc:
            raise ConfigurationError("install with `uv sync --extra ollama`") from exc
        return make(OllamaEmbeddings(model=cfg.name, base_url=settings.ollama_base_url))
    raise ConfigurationError(f"unsupported embedding provider '{cfg.provider}'")
