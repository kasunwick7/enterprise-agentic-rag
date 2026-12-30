"""Where long-term memories live, and the per-user view of them.

The backend is LangGraph's ``BaseStore``: namespaced JSON documents with optional vector search.
It follows the checkpointer's backend (in-memory, SQLite or Postgres with pgvector) and is
deliberately **not** Pinecone: personal notes stay apart from the company knowledge base, and
"forget me" is one delete in one namespace.

:class:`UserMemory` is the only code that builds a user's namespace. Callers pass the
authenticated user id, never a namespace, so there is a single place to get isolation right.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import aiosqlite
from langchain_core.embeddings import Embeddings
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from bank_assistant.config import MemorySettings
from bank_assistant.errors import AppError, EmbeddingError, MemoryStoreError
from bank_assistant.logging_setup import get_logger
from bank_assistant.memory.models import Memory, MemoryKind
from bank_assistant.postgres import open_pool
from bank_assistant.resilience.guard import Dependency, Resilience
from bank_assistant.retrieval.embeddings import Embedder

log = get_logger(__name__)


def user_key(user_id: str) -> str:
    """A stable, opaque namespace label for a user.

    Hashed because store namespaces are joined with dots and matched by prefix: a raw id with a
    dot or a wildcard in it could address someone else's notes. A fixed-length hex digest cannot.
    """
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:32]


class StoreEmbeddings(Embeddings):
    """Our embedding port, in the shape the store expects.

    The store embeds notes *and* queries through ``embed_documents``. That suits memory: notes
    and questions are both short sentences, so a symmetric comparison is the right one.
    """

    def __init__(self, embedder: Embedder, dep: Dependency) -> None:
        self.embedder = embedder
        self.dep = dep

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self.dep.call(lambda: self.embedder.embed_documents(texts))

    async def aembed_query(self, text: str) -> list[float]:
        return (await self.aembed_documents([text]))[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("the store is async only")

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError("the store is async only")


def store_embeddings(embedder: Embedder, resilience: Resilience, timeout_s: float) -> Embeddings:
    # The same dependency name as search: one provider, one breaker.
    dep = resilience.dependency(
        "retrieval.embedding", EmbeddingError, timeout_s=timeout_s, label="embedding"
    )
    return StoreEmbeddings(embedder, dep)


@asynccontextmanager
async def open_store(
    settings: MemorySettings, embeddings: Embeddings | None = None, dimensions: int = 768
) -> AsyncIterator[BaseStore]:
    """Open the store. Without ``embeddings`` it has no vector search (e.g. for the CLI)."""
    index: Any = (
        {"dims": dimensions, "embed": embeddings, "fields": ["text"]} if embeddings else None
    )
    if settings.checkpointer == "memory":
        yield InMemoryStore(index=index)
    elif settings.checkpointer == "sqlite":
        from langgraph.store.sqlite.aio import AsyncSqliteStore

        settings.store_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(settings.store_path, isolation_level=None) as conn:
            store = AsyncSqliteStore(conn, index=index)
            await store.setup()
            log.info("memory_store_ready", backend="sqlite", path=str(settings.store_path))
            yield store
    else:
        from langgraph.store.postgres.aio import AsyncPostgresStore

        async with open_pool(
            settings.postgres_url, max_size=settings.store_pool_size, purpose="the memory store"
        ) as pool:
            pg_store = AsyncPostgresStore(pool, index=index)
            await pg_store.setup()  # creates/migrates the tables and the pgvector index
            log.info("memory_store_ready", backend="postgres")
            yield pg_store


@dataclass
class Recall:
    notes: list[Memory] = field(default_factory=list)
    degraded: bool = False  # similarity search failed; the newest notes were used instead


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


class UserMemory:
    """Read and change one user's notes. Every method takes the authenticated user id."""

    def __init__(
        self, store: BaseStore, settings: MemorySettings, dep: Dependency | None = None
    ) -> None:
        self.store = store
        self.settings = settings.long_term
        self.dep = dep or Dependency("memory.store", MemoryStoreError)

    @staticmethod
    def namespace(user_id: str) -> tuple[str, ...]:
        return ("users", user_key(user_id), "memories")

    async def _call[T](self, fn: Callable[[], Awaitable[T]]) -> T:
        async def run() -> T:
            try:
                return await fn()
            except (AppError, TimeoutError):
                raise
            except Exception as exc:  # driver errors: one type for callers and the breaker
                raise MemoryStoreError(f"memory store failed: {type(exc).__name__}") from exc

        return await self.dep.call(run)

    async def notes(self, user_id: str) -> list[Memory]:
        """All of the user's notes, newest first."""
        ns = self.namespace(user_id)
        items = await self._call(lambda: self.store.asearch(ns, limit=self.settings.max_items))
        notes = [_to_memory(i.key, i.value) for i in items if tuple(i.namespace) == ns]
        return sorted(notes, key=lambda m: m.updated_at, reverse=True)

    async def recall(self, user_id: str, query: str) -> Recall:
        """The notes worth showing the agents for this message.

        Preferences always apply ("answer in bullet points" is never *similar* to a question
        about incidents), so they skip similarity search. Facts and projects are ranked by
        similarity, but only once there are more of them than would be shown anyway: most users
        cost one database read and no embedding call.
        """
        notes = await self.notes(user_id)
        preferences = [n for n in notes if n.kind == "preference"][: self.settings.max_preferences]
        others = [n for n in notes if n.kind != "preference"]
        k = self.settings.recall_k
        if len(others) <= k:
            return Recall([*preferences, *others])
        ns = self.namespace(user_id)
        try:
            # Ask for enough that preferences among the hits cannot crowd out the facts.
            limit = k + len(notes) - len(others)
            hits = await self._call(lambda: self.store.asearch(ns, query=query, limit=limit))
        except AppError as exc:
            log.warning("memory_search_failed", code=exc.code)
            return Recall([*preferences, *others[:k]], degraded=True)
        wanted = [i.key for i in hits if tuple(i.namespace) == ns]
        by_id = {n.id: n for n in others}
        return Recall([*preferences, *[by_id[key] for key in wanted if key in by_id][:k]])

    async def save(
        self,
        user_id: str,
        kind: MemoryKind,
        text: str,
        *,
        memory_id: str | None = None,
        source: Literal["conversation", "feedback"] = "conversation",
    ) -> Memory:
        """Add a note, or replace ``memory_id``. The oldest notes go once the cap is reached."""
        ns = self.namespace(user_id)
        existing = await self.notes(user_id)
        previous = next((n for n in existing if n.id == memory_id), None) or next(
            (n for n in existing if _same(n.text, text)), None
        )
        now = _now()
        note = Memory(
            id=previous.id if previous else (memory_id or uuid.uuid4().hex),
            kind=kind,
            text=text,
            created_at=previous.created_at if previous else now,
            updated_at=now,
            source=source,
        )
        await self._call(
            lambda: self.store.aput(ns, note.id, note.model_dump(exclude={"id"}), index=["text"])
        )
        if previous is None:
            for old in existing[self.settings.max_items - 1 :]:
                await self._call(lambda key=old.id: self.store.adelete(ns, key))  # type: ignore[misc]
        return note

    async def delete(self, user_id: str, memory_id: str) -> bool:
        ns = self.namespace(user_id)
        if await self._call(lambda: self.store.aget(ns, memory_id)) is None:
            return False
        await self._call(lambda: self.store.adelete(ns, memory_id))
        return True

    async def clear(self, user_id: str) -> int:
        """Forget everything about this user."""
        ns = self.namespace(user_id)
        deleted = 0
        while notes := await self.notes(user_id):  # notes() is capped, so repeat until empty
            for note in notes:
                await self._call(lambda key=note.id: self.store.adelete(ns, key))  # type: ignore[misc]
            deleted += len(notes)
        return deleted


def _same(a: str, b: str) -> bool:
    return " ".join(a.lower().split()).rstrip(".") == " ".join(b.lower().split()).rstrip(".")


def _to_memory(key: str, value: dict[str, Any]) -> Memory:
    return Memory.model_validate({**value, "id": key})
