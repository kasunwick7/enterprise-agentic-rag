"""Live end-to-end turn: real LLMs, real Pinecone. Run with ``pytest -m integration``."""

from __future__ import annotations

import pytest

from bank_assistant.auth.principal import Principal, Role
from bank_assistant.config import MemorySettings, get_settings
from bank_assistant.graph.assistant import open_assistant
from bank_assistant.graph.service import FinalEvent, TokenEvent

pytestmark = pytest.mark.integration


async def test_cited_answer_and_follow_up() -> None:
    settings = get_settings().model_copy(update={"memory": MemorySettings(checkpointer="memory")})
    viewer = Principal(user_id="it-viewer", username="it-viewer", role=Role.VIEWER)
    async with open_assistant(settings) as service:
        first = [e async for e in service.stream_turn(viewer, "it-1", "INC-2026-0015 action items")]
        answer = next(e for e in first if isinstance(e, FinalEvent))
        assert any(isinstance(e, TokenEvent) for e in first)
        assert "INC-2026-0015" in {c.doc_id for c in answer.answer.citations}
        assert answer.answer.unknown_markers == []

        second = [e async for e in service.stream_turn(viewer, "it-1", "Who owns the first one?")]
        follow_up = next(e for e in second if isinstance(e, FinalEvent))
        assert follow_up.intent == "follow_up"
        # Answered from the previous turn's documents or a new search: either way, grounded.
        assert "INC-2026-0015" in {c.doc_id for c in follow_up.answer.citations}
        assert follow_up.answer.unknown_markers == []


async def test_viewer_cannot_reach_confidential_documents() -> None:
    settings = get_settings().model_copy(update={"memory": MemorySettings(checkpointer="memory")})
    viewer = Principal(user_id="it-viewer", username="it-viewer", role=Role.VIEWER)
    async with open_assistant(settings) as service:
        events = [
            e
            async for e in service.stream_turn(
                viewer, "it-2", "When are payments declined if fraud scoring is unavailable?"
            )
        ]
    final = next(e for e in events if isinstance(e, FinalEvent))
    levels = {c.access_level for c in final.answer.citations}
    assert levels <= {"public", "internal"}
    assert not {"PRD-RSK-001", "ARC-PAY-001"} & {c.doc_id for c in final.answer.citations}
