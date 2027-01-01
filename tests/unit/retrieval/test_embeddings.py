from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.embeddings import Embeddings
from pydantic import SecretStr

from bank_assistant.config import EmbeddingSettings, Settings
from bank_assistant.errors import EmbeddingError
from bank_assistant.resilience import is_transient
from bank_assistant.retrieval.embeddings import LangChainEmbedder, build_embedder


class RateLimited(Exception):
    status_code = 429


class FakeEmbeddings(Embeddings):
    def __init__(self, dims: int = 4, fail_first: int = 0) -> None:
        self.dims = dims
        self.fail_first = fail_first
        self.calls: list[tuple[int, dict[str, Any]]] = []
        self.in_flight = self.max_in_flight = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError

    async def aembed_documents(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        self.calls.append((len(texts), kwargs))
        if self.fail_first:
            self.fail_first -= 1
            raise RateLimited("quota")
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(0.01)
        self.in_flight -= 1
        return [[float(len(t))] * self.dims for t in texts]

    async def aembed_query(self, text: str, **kwargs: Any) -> list[float]:
        self.calls.append((1, kwargs))
        return [1.0] * self.dims


def _embedder(fake: FakeEmbeddings, **kwargs: Any) -> LangChainEmbedder:
    return LangChainEmbedder(fake, model_id="fake:e", dimensions=4, **kwargs)


async def test_batches_preserve_order_and_cap_concurrency() -> None:
    fake = FakeEmbeddings()
    texts = ["a" * n for n in range(1, 11)]
    vectors = await _embedder(fake, batch_size=3, max_concurrency=2).embed_documents(texts)
    assert [v[0] for v in vectors] == [float(n) for n in range(1, 11)]
    assert [size for size, _ in fake.calls] == [3, 3, 3, 1]
    assert fake.max_in_flight <= 2


async def test_task_type_kwargs_are_passed_per_direction() -> None:
    fake = FakeEmbeddings()
    embedder = _embedder(
        fake, document_kwargs={"task_type": "DOC"}, query_kwargs={"task_type": "QUERY"}
    )
    await embedder.embed_documents(["x"])
    await embedder.embed_query("y")
    assert [kw for _, kw in fake.calls] == [{"task_type": "DOC"}, {"task_type": "QUERY"}]


async def test_transient_errors_are_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)  # don't actually back off in tests
    fake = FakeEmbeddings(fail_first=1)
    assert len(await _embedder(fake).embed_documents(["x"])) == 1
    assert len(fake.calls) == 2


async def test_wrong_dimensions_raise_embedding_error() -> None:
    with pytest.raises(EmbeddingError, match="unexpected size"):
        await _embedder(FakeEmbeddings(dims=3)).embed_documents(["x"])


@pytest.mark.parametrize(
    ("exc", "transient"),
    [(RateLimited(), True), (TimeoutError(), True), (ValueError("bad"), False)],
)
def test_is_transient(exc: Exception, transient: bool) -> None:
    assert is_transient(exc) is transient


_real_sleep = asyncio.sleep


async def _no_sleep(_: float) -> None:
    await _real_sleep(0)


def test_openai_embedder_gets_the_configured_key_and_size(settings: Settings) -> None:
    """Runs where the optional provider is installed: CI uses --all-extras."""
    pytest.importorskip("langchain_openai")
    configured = settings.model_copy(
        update={
            "openai_api_key": SecretStr("test-key"),
            "embedding": EmbeddingSettings(model="openai:text-embedding-3-small", dimensions=256),
        }
    )

    embedder = build_embedder(configured)
    assert isinstance(embedder, LangChainEmbedder)
    client: Any = embedder.embeddings

    assert client.openai_api_key.get_secret_value() == "test-key"
    assert client.dimensions == 256
