"""Long-term memory and feedback on the real backends: Postgres with pgvector, real embeddings.

Needs the Docker services (infra/compose.yaml). Uses a throwaway user and removes its data.
"""

from __future__ import annotations

import uuid

import pytest

from bank_assistant.auth.principal import Principal, Role
from bank_assistant.config import get_settings
from bank_assistant.feedback.models import AnswerRecord
from bank_assistant.feedback.service import NAMESPACE, FeedbackService
from bank_assistant.memory.store import UserMemory, open_store, store_embeddings, user_key
from bank_assistant.resilience.guard import Resilience
from bank_assistant.retrieval.embeddings import build_embedder

pytestmark = pytest.mark.integration


async def test_notes_and_ratings_survive_a_restart_in_postgres() -> None:
    settings = get_settings()
    if settings.memory.checkpointer != "postgres":
        pytest.skip("MEMORY__CHECKPOINTER is not postgres")
    embeddings = store_embeddings(build_embedder(settings), Resilience.disabled(), 20.0)
    dims = settings.embedding.dimensions
    me, other = (f"it-{uuid.uuid4().hex}" for _ in range(2))
    facts = [
        "Works in the virtual cards team.",
        "Preparing the certificate rotation plan for NorthGate.",
        "Is based in the Kandy office.",
        "Looks after the savings goals product.",
        "Reports to the head of digital channels.",
        "Is learning Python for data analysis.",
        "Is on call every second week.",
    ]
    async with open_store(settings.memory, embeddings, dims) as store:
        memory = UserMemory(store, settings.memory)
        for fact in facts:
            await memory.save(me, "fact", fact)
        await memory.save(me, "preference", "Prefers bullet points.")
        await memory.save(other, "fact", "Someone else's secret project.")
    try:
        async with open_store(settings.memory, embeddings, dims) as store:  # a new process
            memory = UserMemory(store, settings.memory)
            recall = await memory.recall(me, "How do I renew an expiring TLS certificate?")
            assert not recall.degraded
            texts = [n.text for n in recall.notes]
            assert texts[0] == "Prefers bullet points."  # always applies
            assert texts[1] == "Preparing the certificate rotation plan for NorthGate."
            assert len(texts) == 1 + settings.memory.long_term.recall_k
            assert "Someone else's secret project." not in texts

            who = Principal(user_id=me, username=me, role=Role.VIEWER)
            answer = AnswerRecord(answer_id=str(uuid.uuid4()), question="q", answer="a")
            feedback = FeedbackService(store)
            await feedback.rate(who, answer, "down", ["incorrect"])
            await feedback.rate(who, answer, "up")
            mine = [r for r in await feedback.records() if r.user_key == user_key(me)]
            assert [r.rating for r in mine] == ["up"]
            await store.adelete(NAMESPACE, f"{user_key(me)}-{answer.answer_id}")
    finally:
        async with open_store(settings.memory, embeddings, dims) as store:
            memory = UserMemory(store, settings.memory)
            assert await memory.clear(me) == len(facts) + 1
            assert len(await memory.notes(other)) == 1  # clearing one user leaves the others
            await memory.clear(other)
