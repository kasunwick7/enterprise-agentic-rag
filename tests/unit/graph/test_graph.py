"""The compiled agent graph end to end, with scripted LLMs and a fake retriever."""

from __future__ import annotations

from typing import Any

import pytest

from bank_assistant.auth.principal import Role
from bank_assistant.config import GraphSettings, MemorySettings, Settings
from bank_assistant.errors import InvalidRequestError, LLMError, VectorStoreError
from bank_assistant.graph.events import ActivityEvent, ActivityKind
from bank_assistant.graph.memory import open_checkpointer
from bank_assistant.graph.service import ErrorEvent, TokenEvent
from bank_assistant.knowledge.models import AccessLevel, Department
from tests.unit.graph.harness import (
    FakeRetriever,
    ev,
    final,
    make_harness,
    plan,
    streamed,
    user,
)

ANSWER = "Transfers failed because the pool was exhausted [1]. The fix is in [2]."


async def test_knowledge_question_end_to_end(settings: Settings) -> None:
    h = make_harness(
        settings,
        router=[plan("knowledge", "salary day transfer failures")],
        synthesizer=[ANSWER + " Also see [7]."],
        retriever=FakeRetriever(default=[ev("INC-2025-0012"), ev("RBK-PAY-001")]),
    )
    events = await h.turn("Why do transfers fail on salary day?")
    result = final(events)

    assert result.intent == "knowledge"
    assert [c.doc_id for c in result.answer.citations] == ["INC-2025-0012", "RBK-PAY-001"]
    # [7] cited a source that was never shown: the output guard removed it from the answer.
    assert result.answer.unknown_markers == []
    assert "[7]" not in result.message
    assert result.answer.validation is not None
    assert result.answer.validation.status == "revised"
    assert "Removed 1 citation(s) to no source." in result.answer.validation.issues
    assert result.answer.citations[0].pages == "1-2"
    assert not result.answer.degraded
    # Tokens stream as a draft and add up to the final message.
    assert sum(isinstance(e, TokenEvent) for e in events) > 3
    assert streamed(events) == ANSWER + " Also see [7]."  # the draft; final is authoritative
    # The activity feed narrates every stage.
    kinds = {e.kind for e in events if isinstance(e, ActivityEvent)}
    assert {ActivityKind.MEMORY, ActivityKind.ROUTING, ActivityKind.RETRIEVAL} <= kinds
    assert ActivityKind.RESPONSE in kinds
    # Documents reach the model wrapped as data.
    prompt = h.synthesizer.calls[0][-1].text
    assert '<document n="1" id="INC-2025-0012"' in prompt
    assert "Body of INC-2025-0012." in prompt


@pytest.mark.parametrize(
    ("role", "clearance"),
    [
        (Role.VIEWER, AccessLevel.INTERNAL),
        (Role.ANALYST, AccessLevel.CONFIDENTIAL),
        (Role.ADMIN, AccessLevel.RESTRICTED),
    ],
)
async def test_clearance_comes_from_the_principal(
    settings: Settings, role: Role, clearance: AccessLevel
) -> None:
    h = make_harness(settings, router=[plan("knowledge", "q")], synthesizer=["ok [1]"])
    h.retriever.default = [ev("POL-OPS-001")]
    await h.turn("what is the policy?", principal=user(role))
    assert h.retriever.calls[0][1] is clearance


async def test_greeting_skips_retrieval(settings: Settings) -> None:
    h = make_harness(settings, router=[plan("greeting")], synthesizer=["Hello! I can help."])
    result = final(await h.turn("hi there"))
    assert h.retriever.calls == []
    assert result.intent == "greeting"
    assert "(no documents were retrieved" in h.synthesizer.calls[0][-1].text


async def test_follow_up_sees_history_and_threads_are_isolated(settings: Settings) -> None:
    h = make_harness(
        settings,
        router=[
            plan("knowledge", "INC-2026-0015"),
            plan("follow_up", "INC-2026-0015 action items"),
        ],
        synthesizer=["It was a certificate expiry [1].", "The action items are [1]."],
        retriever=FakeRetriever(default=[ev("INC-2026-0015")]),
    )
    await h.turn("What happened in INC-2026-0015?")
    await h.turn("What were its action items?")

    second_plan_prompt = h.router.calls[1][-1].text
    assert "User: What happened in INC-2026-0015?" in second_plan_prompt
    assert "Assistant: It was a certificate expiry [1]." in second_plan_prompt
    assert "LATEST user message:\nWhat were its action items?" in second_plan_prompt
    # The earlier answer's sources travel with it, so "[1]" can be resolved later.
    assert "(Sources: [1] INC-2026-0015 (Title of INC-2026-0015))" in second_plan_prompt
    assert h.retriever.calls[1][0] == "INC-2026-0015 action items"
    # The synthesizer gets the earlier turn as real chat messages.
    assert [m.type for m in h.synthesizer.calls[1][1:]] == ["human", "ai", "human"]

    me = user(Role.VIEWER)
    history = await h.service.history(me, "t1")
    assert len(history) == 4
    assert history[1]["sources"] == [
        {"marker": "1", "doc_id": "INC-2026-0015", "title": "Title of INC-2026-0015"}
    ]
    # Same thread id, different user: a different conversation.
    assert await h.service.history(user(Role.VIEWER, "someone-else"), "t1") == []


async def test_follow_up_without_search_reuses_the_previous_evidence(settings: Settings) -> None:
    h = make_harness(
        settings,
        router=[plan("knowledge", "INC-2026-0015"), plan("follow_up")],
        synthesizer=["Certificate expiry [1].", "The owner is Ruwan Silva [1]."],
        retriever=FakeRetriever(default=[ev("INC-2026-0015")]),
    )
    await h.turn("What happened in INC-2026-0015?")
    events = await h.turn("Who owns the first action item?")
    result = final(events)
    assert len(h.retriever.calls) == 1  # no new search
    assert [c.doc_id for c in result.answer.citations] == ["INC-2026-0015"]
    assert result.answer.unknown_markers == []
    assert '<document n="1" id="INC-2026-0015"' in h.synthesizer.calls[1][-1].text
    assert any(isinstance(e, ActivityEvent) and "Reusing 1 passages" in e.message for e in events)


async def test_evidence_is_reset_between_turns(settings: Settings) -> None:
    h = make_harness(
        settings,
        router=[plan("knowledge", "first"), plan("greeting")],
        synthesizer=["one [1]", "hello"],
        retriever=FakeRetriever(default=[ev("INC-2025-0012")]),
    )
    await h.turn("first question")
    second = final(await h.turn("thanks!"))
    assert second.answer.citations == []
    assert second.retrievals == []
    assert "(no documents were retrieved" in h.synthesizer.calls[1][-1].text


async def test_planner_failure_falls_back_to_a_direct_search(settings: Settings) -> None:
    h = make_harness(
        settings,
        router=[LLMError("quota exhausted")],
        synthesizer=["Here is what I found [1]."],
        retriever=FakeRetriever(default=[ev("POL-SEC-001")]),
    )
    result = final(await h.turn("password rules?"))
    assert h.retriever.calls[0][0] == "password rules?"
    assert [e.node for e in result.errors] == ["supervisor"]
    assert result.answer.degraded
    assert any("planning was unavailable" in n for n in result.answer.notes)


async def test_search_outage_degrades_to_an_answer_without_evidence(settings: Settings) -> None:
    h = make_harness(
        settings,
        router=[plan("knowledge", "a", "b")],
        synthesizer=["I could not find documents for this."],
        retriever=FakeRetriever(default=VectorStoreError("pinecone down")),
    )
    result = final(await h.turn("anything"))
    assert len(h.router.calls) == 1  # no re-plan: search itself is down
    assert [e.code for e in result.errors] == ["vector_store_unavailable"] * 2
    assert all(r.error for r in result.retrievals)
    assert any("searches failed" in n for n in result.answer.notes)


async def test_partial_search_failure_keeps_other_results(settings: Settings) -> None:
    retriever = FakeRetriever(
        results={"good": [ev("RBK-SEC-001")], "bad": VectorStoreError("timeout")}
    )
    h = make_harness(
        settings,
        router=[plan("knowledge", "good", "bad")],
        synthesizer=["Rotate it like this [1]."],
        retriever=retriever,
    )
    result = final(await h.turn("how to rotate a cert?"))
    assert [c.doc_id for c in result.answer.citations] == ["RBK-SEC-001"]
    assert result.answer.degraded


async def test_crashing_retrieval_agent_is_isolated_by_its_error_handler(
    settings: Settings,
) -> None:
    h = make_harness(
        settings,
        router=[plan("knowledge", "q")],
        synthesizer=["I could not search the knowledge base just now."],
        retriever=FakeRetriever(default="not a RetrievalResult"),  # agent code will crash
    )
    events = await h.turn("anything")
    result = final(events)
    assert [e.node for e in result.errors] == ["retrieval_agent"]
    assert result.message == "I could not search the knowledge base just now."
    assert any(isinstance(e, ActivityEvent) and e.kind is ActivityKind.ERROR for e in events)


async def test_synthesizer_failure_returns_a_fallback_answer(settings: Settings) -> None:
    h = make_harness(
        settings,
        router=[plan("knowledge", "q")],
        synthesizer=[RuntimeError("model crashed")],
        retriever=FakeRetriever(default=[ev("INC-2026-0004"), ev("INC-2026-0004", chunk=1)]),
    )
    events = await h.turn("why?")
    result = final(events)
    assert "couldn't generate a full answer" in result.message
    assert "[1] INC-2026-0004" in result.message
    assert result.message.count("INC-2026-0004:") == 1  # listed once per document
    assert result.answer.degraded
    assert [e.node for e in result.errors] == ["response_agent"]
    assert not any(isinstance(e, TokenEvent) for e in events)


async def test_weak_evidence_triggers_exactly_one_replan(settings: Settings) -> None:
    retriever = FakeRetriever(
        results={
            "narrow": [ev("MTG-PAY-2026-07", rerank=0.01)],
            "broader": [ev("POL-OPS-002", rerank=0.8)],
        }
    )
    h = make_harness(
        settings,
        router=[plan("knowledge", "narrow"), plan("knowledge", "broader")],
        synthesizer=["The freeze rules are in [1]."],
        retriever=retriever,
    )
    result = final(await h.turn("change freeze?"))
    assert [c[0] for c in retriever.calls] == ["narrow", "broader"]
    feedback = h.router.calls[1][-1].text
    assert '"narrow"' in feedback
    assert "MTG-PAY-2026-07" in feedback
    assert result.answer.citations[0].doc_id == "POL-OPS-002"  # best evidence first


async def test_step_budget_stops_further_dispatches(settings: Settings) -> None:
    h = make_harness(
        settings,
        router=[plan("knowledge", "narrow"), plan("knowledge", "broader")],
        synthesizer=["Not found in the documents."],
        retriever=FakeRetriever(default=[]),
        graph=GraphSettings(max_steps=1),
    )
    events = await h.turn("obscure question")
    assert [c[0] for c in h.retriever.calls] == ["narrow"]
    assert any(isinstance(e, ActivityEvent) and "Step budget" in e.message for e in events)


async def test_invalid_planner_filters_are_dropped_not_trusted(settings: Settings) -> None:
    search = {
        "query": "pool incidents",
        "filters": {"departments": ["Payments", "marketing"], "date_from": "last year"},
    }
    h = make_harness(
        settings,
        router=[plan("knowledge", search)],
        synthesizer=["ok"],
        retriever=FakeRetriever(default=[ev("INC-2026-0004")]),
    )
    events = await h.turn("payments pool incidents")
    filters = h.retriever.calls[0][2]
    assert filters is not None
    assert filters.departments == [Department.PAYMENTS]
    assert filters.date_from is None
    dropped = next(e for e in events if isinstance(e, ActivityEvent) and "Ignored" in e.message)
    assert dropped.data["dropped"] == ["department=marketing", "date_from=last year"]


async def test_a_filter_can_focus_a_search_but_never_hide_the_answer(settings: Settings) -> None:
    """The planner filtered on the outage's dates, which excluded the policy that answers the
    question, and the assistant said the documents do not contain it."""

    class DateFiltered(FakeRetriever):
        async def search(self, query: str, **kw: Any) -> Any:
            only_may = kw.get("filters") is not None
            self.default = [ev("INC-2025-0031", 0.9)]
            if not only_may:
                self.default = [ev("INC-2025-0031", 0.9), ev("POL-OPS-001", 0.8)]
            return await super().search(query, **kw)

    outage = {
        "query": "May 2025 outage reporting",
        "filters": {"date_from": "2025-05-01", "date_to": "2025-06-30"},
    }
    h = make_harness(
        settings,
        router=[plan("knowledge", outage)],
        synthesizer=["Yes: 96 minutes [1], over the 60 minute limit [2]."],
        retriever=DateFiltered(),
    )
    result = final(await h.turn("Did the May 2025 outage have to be reported?"))
    assert [c[2] is None for c in h.retriever.calls] == [False, True]
    assert [c.doc_id for c in result.answer.citations] == ["INC-2025-0031", "POL-OPS-001"]


async def test_an_unfiltered_search_is_not_repeated(settings: Settings) -> None:
    filtered = {"query": "pool", "filters": {"severity": ["SEV1"]}}
    h = make_harness(
        settings,
        router=[plan("knowledge", filtered, {"query": "pool"})],
        synthesizer=["ok"],
        retriever=FakeRetriever(default=[ev("INC-2026-0004")]),
    )
    await h.turn("pool incidents")
    assert [(c[0], c[2] is None) for c in h.retriever.calls] == [("pool", False), ("pool", True)]


async def test_long_conversations_are_summarised(settings: Settings) -> None:
    long_answer = "word " * 600  # ~750 estimated tokens
    h = make_harness(
        settings,
        router=[plan("greeting"), plan("greeting"), plan("greeting")],
        synthesizer=[long_answer, long_answer, "short"],
        worker=["User greeted twice; no documents discussed."],
        memory=MemorySettings(
            checkpointer="memory", summarize_after_tokens=1000, keep_recent_messages=2
        ),
    )
    await h.turn("hello")
    assert h.worker.calls == []  # under budget
    await h.turn("hello again")
    assert len(h.worker.calls) == 1
    history = await h.service.history(user(Role.VIEWER), "t1")
    assert [m["content"] for m in history if m["role"] == "user"] == ["hello again"]
    await h.turn("and again")
    assert "User greeted twice" in h.synthesizer.calls[2][1].text  # summary reaches the prompt


async def test_summariser_failure_does_not_fail_the_turn(settings: Settings) -> None:
    h = make_harness(
        settings,
        router=[plan("greeting"), plan("greeting")],
        synthesizer=["word " * 600, "word " * 600],
        worker=[RuntimeError("worker down")],
        memory=MemorySettings(
            checkpointer="memory", summarize_after_tokens=1000, keep_recent_messages=2
        ),
    )
    await h.turn("hello")
    result = final(await h.turn("hello again"))
    assert [e.node for e in result.errors] == ["summarize_memory"]
    assert len(await h.service.history(user(Role.VIEWER), "t1")) == 4  # nothing was lost


@pytest.mark.parametrize(("message", "thread"), [("", "t1"), ("x" * 4001, "t1"), ("hi", "../etc")])
async def test_invalid_requests_are_rejected(settings: Settings, message: str, thread: str) -> None:
    h = make_harness(settings)
    with pytest.raises(InvalidRequestError):
        await h.turn(message, thread=thread)


async def test_unexpected_failure_becomes_a_safe_error_event(settings: Settings) -> None:
    h = make_harness(settings, router=[plan("greeting")], synthesizer=["hi"])

    def broken(*args: object, **kwargs: object) -> None:
        raise AttributeError("'NoneType' object has no attribute 'stream'")  # a runtime bug

    h.service.graph.astream = broken  # type: ignore[method-assign,assignment]
    events = await h.turn("hello")
    assert len(events) == 1
    error = events[0]
    assert isinstance(error, ErrorEvent)
    assert error.code == "internal_error"
    assert "NoneType" not in error.message  # no internals leak to the user


async def test_sqlite_checkpoints_survive_a_restart(settings: Settings, tmp_path) -> None:  # type: ignore[no-untyped-def]
    memory = MemorySettings(checkpointer="sqlite", sqlite_path=tmp_path / "state" / "cp.sqlite")
    async with open_checkpointer(memory) as saver:
        h = make_harness(
            settings,
            router=[plan("knowledge", "q")],
            synthesizer=["Answer [1]."],
            retriever=FakeRetriever(default=[ev("INC-2025-0012")]),
            checkpointer=saver,
        )
        await h.turn("first question")
    async with open_checkpointer(memory) as saver:  # a new process, same database
        h = make_harness(settings, checkpointer=saver)
        state = (
            await h.service.graph.aget_state({"configurable": {"thread_id": "u-viewer::t1"}})
        ).values
        assert [m.text for m in state["messages"]] == ["first question", "Answer [1]."]
        assert type(state["evidence"][0]).__name__ == "Evidence"  # typed objects, revived safely


async def test_unreadable_memory_becomes_a_dependency_error(settings: Settings) -> None:
    h = make_harness(settings, router=[plan("greeting")], synthesizer=["hi"])
    h.service.graph = None  # type: ignore[assignment]  # nothing can read the checkpoints
    [error] = await h.turn("hello")
    assert isinstance(error, ErrorEvent)
    assert error.code == "dependency_unavailable"
    assert error.retryable
