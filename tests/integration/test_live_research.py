"""Live research: real LLMs and the real ingested corpus (data/processed/documents).

Run with ``pytest -m integration``. Needs the corpus ingested (``uv run bank-ingest``); the
MCP server is not needed (tools are switched off here so only research is exercised).
"""

from __future__ import annotations

import pytest

from bank_assistant.auth.principal import Principal, Role
from bank_assistant.config import MemorySettings, ResearchSettings, get_settings
from bank_assistant.graph.assistant import open_assistant
from bank_assistant.graph.events import ActivityEvent, ActivityKind
from bank_assistant.graph.service import FinalEvent

pytestmark = pytest.mark.integration

ANALYST = Principal(user_id="it-analyst", username="it-analyst", role=Role.ANALYST)
VIEWER = Principal(user_id="it-viewer", username="it-viewer", role=Role.VIEWER)
QUESTION = (
    "Across all of our 2026 incidents, what were the recurring root causes, "
    "and which services did each cause affect?"
)
CONFIDENTIAL_INCIDENT = "INC-2026-0044"  # analysts may read it, viewers may not


def settings(**research: object) -> object:
    base = get_settings()
    return base.model_copy(
        update={
            "memory": MemorySettings(checkpointer="memory"),
            "tools": base.tools.model_copy(update={"enabled": False}),
            "research": ResearchSettings(**research),  # type: ignore[arg-type]
        }
    )


async def ask(principal: Principal, thread: str, **research: object) -> list[object]:
    async with open_assistant(settings(**research)) as service:  # type: ignore[arg-type]
        return [e async for e in service.stream_turn(principal, thread, QUESTION)]


def research_messages(events: list[object]) -> list[str]:
    return [
        e.message
        for e in events
        if isinstance(e, ActivityEvent) and e.kind is ActivityKind.RESEARCH
    ]


async def test_analyst_research_covers_the_incidents_and_cites_them() -> None:
    events = await ask(ANALYST, "it-research-1")
    final = next(e for e in events if isinstance(e, FinalEvent))
    assert any(m.startswith("Exploration selected") for m in research_messages(events))
    cited = {c.doc_id for c in final.answer.citations}
    assert len(cited) >= 4, cited
    assert all(d.startswith("INC-2026-") for d in cited)
    assert final.answer.unknown_markers == []
    assert "pool" in final.message.lower()  # connection pool exhaustion recurred twice


async def test_viewer_research_never_reaches_confidential_incidents() -> None:
    events = await ask(VIEWER, "it-research-2")
    final = next(e for e in events if isinstance(e, FinalEvent))
    assert CONFIDENTIAL_INCIDENT not in {c.doc_id for c in final.answer.citations}
    assert CONFIDENTIAL_INCIDENT not in final.message


async def test_forced_recursion_still_answers_with_citations() -> None:
    events = await ask(ANALYST, "it-research-3", batch_chars=900, max_batches=2)
    final = next(e for e in events if isinstance(e, FinalEvent))
    assert any("to depth 1" in m for m in research_messages(events))
    assert final.answer.citations
