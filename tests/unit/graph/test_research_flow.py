"""The research agent inside the main graph: routing, streaming, citations, failure."""

from __future__ import annotations

from typing import Any

from bank_assistant.auth.principal import Role
from bank_assistant.config import Settings
from bank_assistant.graph.events import ActivityEvent, ActivityKind
from bank_assistant.graph.service import scoped_thread_id
from bank_assistant.research.models import ResearchReport
from tests.unit.graph.harness import FakeRetriever, ev, final, make_harness, plan, streamed, user
from tests.unit.research.support import MemoryDocumentStore, ResearchBrain, corpus

ANALYST = user(Role.ANALYST)
QUESTION = "What were the recurring causes of our incidents?"
ANSWER = "Connection pool exhaustion recurred on the payment-gateway [1] [3]."


def research_harness(settings: Settings, brain: Any = None, **kw: Any) -> Any:
    return make_harness(
        settings,
        router=[plan("knowledge", research_task=QUESTION)],
        synthesizer=[ANSWER],
        documents=kw.pop("documents", MemoryDocumentStore(corpus())),
        respond=brain or ResearchBrain(),
        **kw,
    )


def activity(events: list[Any], kind: ActivityKind) -> list[ActivityEvent]:
    return [e for e in events if isinstance(e, ActivityEvent) and e.kind is kind]


async def test_research_answers_with_citations_to_the_sections_it_read(settings: Settings) -> None:
    h = research_harness(settings)
    events = await h.turn(QUESTION, principal=ANALYST)
    result = final(events)

    assert result.message == ANSWER
    cited = [c.doc_id for c in result.answer.citations]
    assert cited == ["INC-2025-0012", "INC-2026-0004"]  # [1] and [3]: research sections first
    assert h.retriever.calls == []  # research replaced the planned searches

    # The response prompt carries the research report with document numbers, not section ids.
    prompt = str(h.synthesizer.calls[0][-1].content)
    assert "<research_findings>" in prompt
    assert "Scope: only documents this user may read" in prompt
    assert "Merged finding [1] [2] [3] [4] [5] [6] [7] [8]" in prompt
    assert "4 incidents" in prompt


async def test_research_progress_streams_but_its_llm_output_does_not(settings: Settings) -> None:
    h = research_harness(settings)
    events = await h.turn(QUESTION, principal=ANALYST)

    research = [e.message for e in activity(events, ActivityKind.RESEARCH)]
    assert research[0] == f"Researching: {QUESTION}"
    assert any(m.startswith("Exploration selected 8 sections") for m in research)
    assert any(m.startswith("Report: 1 findings") for m in research)

    nested = [
        e for e in activity(events, ActivityKind.NODE) if e.node.startswith("research_agent/")
    ]
    assert {e.node for e in nested} >= {"research_agent/plan", "research_agent/analyze"}
    assert any(e.data.get("label") == "Research · analyse batch" for e in nested)
    # Tokens are the answer only: no analyst JSON leaks into the stream.
    assert streamed(events) == ANSWER


async def test_a_crashed_research_step_falls_back_to_a_direct_search(settings: Settings) -> None:
    class Broken(MemoryDocumentStore):
        async def list_all(self) -> list[Any]:
            raise OSError("document store unavailable")

    retriever = FakeRetriever(default=[ev("INC-2026-0004")])
    h = research_harness(settings, documents=Broken([]), retriever=retriever)
    result = final(await h.turn(QUESTION, principal=ANALYST))

    assert [q for q, _, _ in retriever.calls] == [QUESTION]
    assert [c.doc_id for c in result.answer.citations] == ["INC-2026-0004"]
    assert any("research step failed" in n for n in result.answer.notes)


async def test_without_a_document_store_research_tasks_become_searches(settings: Settings) -> None:
    retriever = FakeRetriever(default=[ev("INC-2026-0004")])
    h = make_harness(
        settings,
        router=[plan("knowledge", "pool exhaustion", research_task=QUESTION)],
        synthesizer=["Pool exhaustion [1]."],
        retriever=retriever,
    )
    events = await h.turn(QUESTION, principal=ANALYST)
    assert [q for q, _, _ in retriever.calls] == ["pool exhaustion"]
    assert activity(events, ActivityKind.RESEARCH) == []


async def test_research_is_checkpointed_then_cleared_by_the_next_turn(settings: Settings) -> None:
    h = research_harness(settings)
    config = {"configurable": {"thread_id": scoped_thread_id(ANALYST, "t1")}}
    await h.turn(QUESTION, principal=ANALYST)
    state = await h.service.graph.aget_state(config)
    report = state.values["research"]  # survived the checkpoint serializer's allowlist
    assert isinstance(report, ResearchReport)
    assert len(report.sections) == 8

    h.router.replies.append(plan("chitchat"))
    h.synthesizer.replies.append("You're welcome!")
    await h.turn("thanks", principal=ANALYST)
    state = await h.service.graph.aget_state(config)
    assert len(state.values["messages"]) == 4
    assert state.values.get("research") is None
