"""A real store with deterministic embeddings: words hashed into a small vector."""

from __future__ import annotations

import re
import zlib
from collections.abc import Sequence

from langgraph.store.memory import InMemoryStore

from bank_assistant.config import LongTermMemorySettings, MemorySettings
from bank_assistant.memory.store import UserMemory, store_embeddings
from bank_assistant.resilience.guard import Resilience

DIMS = 64


class WordEmbedder:
    model_id = "fake:words"
    dimensions = DIMS

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.down = False

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.down:
            raise ConnectionError("embedding service down")
        return [self._vector(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]

    @staticmethod
    def _vector(text: str) -> list[float]:
        v = [0.01] * DIMS
        for word in re.findall(r"[a-z]+", text.lower()):
            v[zlib.crc32(word.encode()) % DIMS] += 1.0
        return v


def memory_settings(**long_term: object) -> MemorySettings:
    return MemorySettings(
        checkpointer="memory",
        long_term=LongTermMemorySettings.model_validate(long_term),
    )


def user_memory(embedder: WordEmbedder | None = None, **long_term: object) -> UserMemory:
    embeddings = store_embeddings(embedder or WordEmbedder(), Resilience.disabled(), 5.0)
    store = InMemoryStore(index={"dims": DIMS, "embed": embeddings, "fields": ["text"]})
    return UserMemory(store, memory_settings(**long_term))
