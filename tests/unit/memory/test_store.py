"""Long-term notes: isolation between users, recall, caps, and surviving failures."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from langgraph.store.memory import InMemoryStore

from bank_assistant.config import MemorySettings
from bank_assistant.errors import MemoryStoreError
from bank_assistant.memory.store import UserMemory, open_store, store_embeddings, user_key
from bank_assistant.resilience.guard import Resilience
from tests.unit.memory.support import DIMS, WordEmbedder, memory_settings, user_memory

TICK = 0.02  # longer than Windows' ~15 ms clock step, so "newest" is well defined


async def test_notes_belong_to_one_user_only() -> None:
    memory = user_memory()
    # Ids chosen to collide if namespaces were matched by raw prefix or wildcard.
    for uid in ("u-1", "u-10", "u-1.memories", "u_1", "u-%"):
        await memory.save(uid, "fact", f"Belongs to {uid}.")
    for uid in ("u-1", "u-10", "u-1.memories", "u_1", "u-%"):
        assert [n.text for n in await memory.notes(uid)] == [f"Belongs to {uid}."]
    assert await memory.clear("u-1") == 1
    assert await memory.notes("u-1") == []
    assert len(await memory.notes("u-10")) == 1


async def test_nobody_can_delete_another_users_note() -> None:
    memory = user_memory()
    note = await memory.save("mei", "fact", "Works in cards.")
    assert await memory.delete("ruwan", note.id) is False
    assert len(await memory.notes("mei")) == 1
    assert await memory.delete("mei", note.id) is True
    assert await memory.notes("mei") == []


def test_the_namespace_never_contains_the_user_id() -> None:
    assert "ruwan" not in "".join(UserMemory.namespace("ruwan.silva"))
    assert len(user_key("x" * 500)) == 32


async def test_few_notes_are_recalled_without_an_embedding_search() -> None:
    embedder = WordEmbedder()
    memory = user_memory(embedder)
    await memory.save("mei", "fact", "Works in cards.")
    writes = len(embedder.calls)
    recall = await memory.recall("mei", "anything at all")
    assert [n.text for n in recall.notes] == ["Works in cards."]
    assert len(embedder.calls) == writes


async def test_many_notes_are_ranked_but_preferences_always_apply() -> None:
    memory = user_memory(recall_k=1)
    await memory.save("mei", "preference", "Prefers bullet points.")
    await memory.save("mei", "project", "Preparing the certificate rotation plan.")
    await memory.save("mei", "fact", "Looks after virtual cards.")
    recall = await memory.recall("mei", "certificate rotation steps")
    assert [n.text for n in recall.notes] == [
        "Prefers bullet points.",
        "Preparing the certificate rotation plan.",
    ]


async def test_recall_falls_back_to_the_newest_notes_when_embedding_is_down() -> None:
    embedder = WordEmbedder()
    memory = user_memory(embedder, recall_k=1)
    await memory.save("mei", "fact", "Old fact.")
    await asyncio.sleep(TICK)
    await memory.save("mei", "fact", "New fact.")
    embedder.down = True
    recall = await memory.recall("mei", "question")
    assert recall.degraded
    assert [n.text for n in recall.notes] == ["New fact."]


async def test_saving_replaces_and_does_not_duplicate() -> None:
    memory = user_memory()
    first = await memory.save("mei", "fact", "Works in cards.")
    again = await memory.save("mei", "fact", "works in  cards")
    assert again.id == first.id
    assert again.created_at == first.created_at
    moved = await memory.save("mei", "fact", "Works in payments.", memory_id=first.id)
    assert moved.id == first.id
    assert [n.text for n in await memory.notes("mei")] == ["Works in payments."]


async def test_the_oldest_notes_are_dropped_at_the_cap() -> None:
    memory = user_memory(max_items=3)
    for n in range(5):
        await memory.save("mei", "fact", f"Fact number {n}.")
        await asyncio.sleep(TICK)
    kept = [n.text for n in await memory.notes("mei")]
    assert len(kept) == 3
    assert "Fact number 4." in kept
    assert "Fact number 0." not in kept


async def test_driver_errors_become_one_error_type() -> None:
    class BrokenStore(InMemoryStore):
        async def asearch(self, *args: object, **kwargs: object) -> None:  # type: ignore[override]
            raise OSError("connection reset")

    memory = UserMemory(BrokenStore(), memory_settings())
    with pytest.raises(MemoryStoreError):
        await memory.notes("mei")


async def test_sqlite_store_survives_a_restart(tmp_path: Path) -> None:
    settings = MemorySettings(checkpointer="sqlite", store_path=tmp_path / "memory.sqlite")
    embeddings = store_embeddings(WordEmbedder(), Resilience.disabled(), 5.0)
    async with open_store(settings, embeddings, DIMS) as store:
        await UserMemory(store, settings).save("mei", "fact", "Works in cards.")
    async with open_store(settings, embeddings, DIMS) as store:
        memory = UserMemory(store, settings)
        assert [n.text for n in await memory.notes("mei")] == ["Works in cards."]
        for n in range(6):  # enough facts that recall uses the vector index
            await memory.save("mei", "fact", f"Unrelated detail {n}.")
        recall = await memory.recall("mei", "works in cards")
        assert recall.notes[0].text == "Works in cards."
        assert not recall.degraded
