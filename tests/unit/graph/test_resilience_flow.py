"""Failure drills through the real compiled graph: one failure must not become a failed turn.

The "butterfly effect" in a multi-agent graph: a small failure in one agent spreads, through
shared state, retries or time, into a broken turn. Each test injects one failure and checks
that the turn still ends with an answer, that the failure is recorded where it happened, and
that it did not spread (other agents' work kept, nothing retried that should not be, the
answer's time protected).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from bank_assistant.config import GraphSettings, ModelSlot, Settings
from bank_assistant.graph.events import ActivityEvent, ActivityKind
from bank_assistant.graph.service import ErrorEvent, FinalEvent
from bank_assistant.resilience.breaker import BreakerBoard
from bank_assistant.resilience.faults import FaultInjector
from bank_assistant.resilience.guard import Resilience
from bank_assistant.retrieval.hybrid import RetrievalDiagnostics, RetrievalResult
from tests.unit.graph.harness import FakeRetriever, ev, final, make_harness, plan

ANSWER = "Pool exhaustion caused it [1]."
FALLBACK = "I'm sorry, I couldn't generate a full answer right now."


def drills(faults: str = "", *, threshold: int = 3, rolls: list[float] | None = None) -> Resilience:
    injector = FaultInjector(random=iter(rolls).__next__ if rolls else FaultInjector().random)
    if faults:
        injector.set(faults)
    return Resilience(BreakerBoard(failure_threshold=threshold, recovery_s=60), injector)


def resilience_events(events: list[Any]) -> list[ActivityEvent]:
    return [e for e in events if isinstance(e, ActivityEvent) and e.kind is ActivityKind.RESILIENCE]


def knowledge_harness(settings: Settings, r: Resilience, **kw: Any) -> Any:
    kw.setdefault("router", [plan("knowledge", "salary day outage")])
    kw.setdefault("synthesizer", [ANSWER])
    kw.setdefault("retriever", FakeRetriever(default=[ev("INC-2026-0004")]))
    return make_harness(settings, resilience=r, **kw)


# --- one agent crashes -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("node", "message_starts", "cited"),
    [
        # Planner crash: answer with whatever was gathered (nothing), not a failed turn.
        ("supervisor", "Pool exhaustion", []),
        # Search crash: the supervisor carries on to the answer.
        ("retrieval_agent", "Pool exhaustion", []),
        # Answer crash: a deterministic answer listing the sources already found.
        ("response_agent", FALLBACK, ["INC-2026-0004"]),
        # Output check crash: the answer is kept, marked unverified.
        ("output_guard", "Pool exhaustion", ["INC-2026-0004"]),
        # Input check crash: fail closed, the unchecked message is not answered.
        ("input_guard", "I couldn't check this message right now", []),
    ],
)
async def test_any_single_agent_crash_still_ends_the_turn_with_an_answer(
    settings: Settings, node: str, message_starts: str, cited: list[str]
) -> None:
    h = knowledge_harness(settings, drills(f"node.{node}"))
    events = await h.turn("Why did transfers fail on salary day?")
    result = final(events)
    assert result.message.startswith(message_starts)
    assert [c.doc_id for c in result.answer.citations] == cited
    assert node in {e.node for e in result.errors}
    assert not any(isinstance(e, ErrorEvent) for e in events)
    assert any(f"node.{node}" in e.message for e in resilience_events(events))


async def test_a_crashed_answer_check_does_not_lose_the_answer(settings: Settings) -> None:
    h = knowledge_harness(settings, drills("node.output_guard"))
    result = final(await h.turn("Why did transfers fail on salary day?"))
    assert result.answer.validation is not None
    assert result.answer.validation.status == "unverified"
    assert result.answer.degraded


async def test_an_intermittent_crash_is_absorbed_by_the_node_retry(settings: Settings) -> None:
    # First attempt fails (roll 0.1 < 0.5), the retry passes (0.9): nobody sees the failure.
    h = knowledge_harness(settings, drills("node.retrieval_agent@0.5", rolls=[0.1, 0.9]))
    result = final(await h.turn("Why did transfers fail on salary day?"))
    assert result.message == ANSWER
    assert [c.doc_id for c in result.answer.citations] == ["INC-2026-0004"]
    assert result.errors == []


async def test_a_failure_after_the_answer_does_not_take_the_answer_with_it(
    settings: Settings,
) -> None:
    from bank_assistant.config import MemorySettings

    memory = MemorySettings(
        checkpointer="memory", summarize_after_tokens=201, keep_recent_messages=2
    )
    h = knowledge_harness(
        settings,
        drills("node.summarize_memory"),
        router=[plan("knowledge", "pool")] * 2,
        synthesizer=["First [1]. " + "x" * 1200, ANSWER],
        memory=memory,
    )
    await h.turn("Why did transfers fail on salary day?")
    result = final(await h.turn("And what was the fix?"))
    assert result.message == ANSWER
    assert "summarize_memory" in {e.node for e in result.errors}


# --- a dependency fails ------------------------------------------------------------------------


async def test_primary_answer_model_down_the_backup_answers(settings: Settings) -> None:
    h = knowledge_harness(
        settings,
        drills("llm.synthesizer.primary"),
        fallbacks={ModelSlot.SYNTHESIZER: ["The backup model says pool exhaustion [1]."]},
    )
    result = final(await h.turn("Why did transfers fail on salary day?"))
    assert result.message == "The backup model says pool exhaustion [1]."
    assert h.synthesizer.calls == []
    assert result.errors == []  # a fallback is not an error the user needs to see


async def test_planner_down_degrades_to_a_direct_search(settings: Settings) -> None:
    h = knowledge_harness(settings, drills("llm.router"))
    result = final(await h.turn("Why did transfers fail on salary day?"))
    assert result.message == ANSWER
    assert h.retriever.calls[0][0] == "Why did transfers fail on salary day?"
    assert any("direct search" in n for n in result.answer.notes)


async def test_every_model_down_still_answers_with_the_sources(settings: Settings) -> None:
    h = knowledge_harness(settings, drills("llm"))
    result = final(await h.turn("Why did transfers fail on salary day?"))
    assert result.message.startswith(FALLBACK)
    assert [c.doc_id for c in result.answer.citations] == ["INC-2026-0004"]
    assert result.answer.degraded


async def test_an_open_breaker_makes_the_next_turns_fast(settings: Settings) -> None:
    """After the planner fails twice, later turns skip it instantly instead of waiting."""
    r = drills(threshold=2)
    h = knowledge_harness(
        settings,
        r,
        router=[TimeoutError("planner slow")] * 2,
        synthesizer=[ANSWER] * 4,
    )
    for i in range(2):
        await h.turn("Why did transfers fail on salary day?", thread=f"t{i}")
    assert r.breakers.open_names() == ["llm.router.primary"]
    events = await h.turn("Why did transfers fail on salary day?", thread="t3")
    assert final(events).message == ANSWER
    assert len(h.router.calls) == 2  # the third turn never called the planner
    assert any("paused after repeated failures" in e.message for e in resilience_events(events))


# --- time ------------------------------------------------------------------------------------


class SlowRetriever(FakeRetriever):
    async def search(self, query: str, **kw: Any) -> RetrievalResult:
        await asyncio.sleep(30)
        return RetrievalResult(
            query=query,
            hits=[],
            diagnostics=RetrievalDiagnostics(
                mode="hybrid", namespaces=[], filters=None, fusion="weighted", reranked=False
            ),
        )


async def test_a_slow_step_cannot_starve_the_answer(settings: Settings) -> None:
    """Without the budget, a 30 s search would hit the 4 s turn timeout and the user would get
    an error. With it, the search is stopped early and the answer still arrives in time."""
    graph = GraphSettings(turn_timeout_s=4.0, answer_reserve_s=2.0, min_step_s=0.5)
    h = knowledge_harness(settings, drills(), retriever=SlowRetriever(), graph=graph)
    t = time.perf_counter()
    events = await h.turn("Why did transfers fail on salary day?")
    elapsed = time.perf_counter() - t
    result = final(events)  # not an ErrorEvent
    # Answered without the search: the citation to a source never found is removed.
    assert result.message == "Pool exhaustion caused it."
    assert elapsed < 4.0
    assert "turn_budget_exhausted" in {e.code for e in result.errors}
    assert any("keep time for the answer" in e.message for e in resilience_events(events))


async def test_no_time_left_skips_the_remaining_plan(settings: Settings) -> None:
    # The deadline sits at 95 s; keeping 79 s for the answer leaves 16 s, less than a step needs.
    graph = GraphSettings(turn_timeout_s=100.0, answer_reserve_s=79.0, min_step_s=20.0)
    h = knowledge_harness(settings, drills(), graph=graph)
    events = await h.turn("Why did transfers fail on salary day?")
    result = final(events)
    assert result.message == "Pool exhaustion caused it."  # no sources, so no citation
    assert h.retriever.calls == []  # the search step was skipped, not started
    assert any("skipping 1 step" in e.message for e in resilience_events(events))


# --- without resilience wiring nothing changes -------------------------------------------------


async def test_faults_are_never_applied_in_production(settings: Settings) -> None:
    from bank_assistant.config import Environment

    prod = settings.model_copy(update={"environment": Environment.PROD})
    r = drills("node.supervisor")
    h = knowledge_harness(prod, r)
    result = final(await h.turn("Why did transfers fail on salary day?"))
    assert result.message == ANSWER
    assert isinstance(result, FinalEvent)
    assert result.errors == []


def test_the_answer_reserve_must_leave_room_for_work() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="answer_reserve_s"):
        GraphSettings(turn_timeout_s=100.0, answer_reserve_s=90.0)
