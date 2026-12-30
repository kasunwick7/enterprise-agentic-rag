"""Tool agent and human approval, through the real compiled graph and ChatService."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest
from langchain_core.messages import ToolMessage

from bank_assistant.auth.principal import Role
from bank_assistant.config import Settings
from bank_assistant.errors import ConflictError
from bank_assistant.graph.events import ActivityEvent, ActivityKind
from bank_assistant.graph.service import ApprovalEvent, FinalEvent
from tests.fakes import FakeSandbox, tool_calls
from tests.unit.graph.harness import final, make_harness, plan, user
from tests.unit.tools.support import executor, tool_settings

ANALYST, ADMIN, VIEWER = user(Role.ANALYST), user(Role.ADMIN), user(Role.VIEWER)
STATS = {"date_from": "2026-01-27", "date_to": "2026-01-31", "service": "payment-gateway"}
BLOCK = {"card_id": "CARD-10005", "reason": "customer reported the card stolen"}


def tool_events(events: list[object]) -> list[ActivityEvent]:
    return [e for e in events if isinstance(e, ActivityEvent) and e.kind is ActivityKind.TOOL]


async def test_analyst_gets_live_data_and_analysis(settings: Settings, tmp_path: Path) -> None:
    sandbox = FakeSandbox("worst day 2026-01-29: 3.67%")
    tools, _ = executor(tmp_path, sandbox=sandbox)
    h = make_harness(
        settings,
        router=[plan("knowledge", tool_task="Find the worst failure day for payment-gateway")],
        worker=[
            tool_calls(("get_transaction_stats", STATS)),
            tool_calls(("python_analysis", {"code": "print(len(data['T1']['rows']))"})),
            "Done: the worst day was 2026-01-29.",
        ],
        synthesizer=["The worst day was 2026-01-29 at 3.67% [T2], from the daily data [T1]."],
        tools=tools,
    )
    events = await h.turn("Which day had the worst payment failures?", principal=ANALYST)
    result = final(events)

    assert [r.tool for r in result.tool_results] == ["get_transaction_stats", "python_analysis"]
    assert all(r.ok for r in result.tool_results)
    assert all(r.data is None for r in result.tool_results)  # raw data stays server-side
    assert [c.marker for c in result.answer.tool_citations] == ["T2", "T1"]
    assert result.answer.unknown_markers == []
    # The analysis saw the earlier result as data["T1"].
    assert set(sandbox.calls[0][1]) == {"T1"}
    # The worker was shown only analyst tools, and got results back with their ids.
    shown = {t["function"]["name"] for t in h.worker.bound_tools}
    assert "block_card" not in shown
    assert "get_transaction_stats" in shown
    second_call = h.worker.calls[1]
    assert isinstance(second_call[-1], ToolMessage)
    assert second_call[-1].text.startswith("[T1] ")
    # Results reach the answer as delimited data.
    prompt = h.synthesizer.calls[0][-1].text
    assert '<tool_result id="T1" tool="get_transaction_stats" status="ok"' in prompt
    assert len(tool_events(events)) >= 4


async def test_viewer_gets_no_tools(settings: Settings, tmp_path: Path) -> None:
    tools, _ = executor(tmp_path)
    h = make_harness(
        settings,
        router=[plan("knowledge", tool_task="list services")],
        synthesizer=["I can only help with documents."],
        tools=tools,
    )
    result = final(await h.turn("Is anything down?", principal=VIEWER))
    assert result.tool_results == []
    assert h.worker.calls == []  # the tool agent never ran
    planner_prompt = h.router.calls[0][0].text
    assert "none for this user's role" in planner_prompt


async def test_tool_the_model_was_not_given_is_refused(settings: Settings, tmp_path: Path) -> None:
    tools, db = executor(tmp_path)
    h = make_harness(
        settings,
        router=[plan("knowledge", tool_task="check card CARD-10001")],
        worker=[tool_calls(("get_card", {"card_id": "CARD-10001"})), "Could not check."],
        synthesizer=["I could not look up that card."],
        tools=tools,
    )
    result = final(await h.turn("Check CARD-10001", principal=ANALYST))
    [refused] = result.tool_results
    assert not refused.ok
    assert "not available" in (refused.error or "")
    assert result.answer.degraded
    assert db.audit_log() == []


async def test_call_budget_stops_a_looping_model(settings: Settings, tmp_path: Path) -> None:
    limited = settings.model_copy(update={"tools": tool_settings(max_calls_per_turn=2)})
    tools, _ = executor(tmp_path, settings=limited.tools)
    h = make_harness(
        limited,
        router=[plan("knowledge", tool_task="list services")],
        worker=[tool_calls(("list_services", {}), ("list_services", {}), ("list_services", {}))],
        synthesizer=["Here is the overview [T1]."],
        tools=tools,
    )
    result = final(await h.turn("Overview", principal=ANALYST))
    assert len(result.tool_results) == 2


async def test_admin_action_pauses_for_approval_then_runs(
    settings: Settings, tmp_path: Path
) -> None:
    tools, db = executor(tmp_path)
    h = make_harness(
        settings,
        router=[plan("knowledge", tool_task="Block card CARD-10005: reported stolen")],
        worker=[tool_calls(("get_card", {"card_id": "CARD-10005"}), ("block_card", BLOCK))],
        synthesizer=["Card CARD-10005 is now blocked [T2]."],
        tools=tools,
    )
    events = await h.turn("Block CARD-10005, the customer says it was stolen", principal=ADMIN)

    pause = events[-1]
    assert isinstance(pause, ApprovalEvent), events[-1]
    assert not any(isinstance(e, FinalEvent) for e in events)
    assert pause.action.tool == "block_card"
    assert pause.action.args == BLOCK
    assert pause.action.id == "T2"
    assert "CARD-10005" in pause.action.summary
    assert [r.tool for r in pause.tool_results] == ["get_card"]  # the read already ran
    assert db.card("CARD-10005")["status"] == "active"  # type: ignore[index]

    # Paused: the conversation takes no new message, and the state is checkpointed.
    assert await h.service.pending_action(ADMIN, "t1") == pause.action
    with pytest.raises(ConflictError):
        await h.turn("hello?", principal=ADMIN)

    resumed = await h.decide(True, principal=ADMIN)
    result = final(resumed)
    assert db.card("CARD-10005")["status"] == "blocked"  # type: ignore[index]
    assert [r.approval for r in result.tool_results] == ["not_needed", "approved"]
    assert [c.marker for c in result.answer.tool_citations] == ["T2"]
    assert await h.service.pending_action(ADMIN, "t1") is None
    audit = db.audit_log()
    assert (audit[0]["action"], audit[0]["approved"]) == ("block_card", 1)
    # The pause does not repeat work: the planner and the tool loop each ran once.
    assert len(h.router.calls) == 1
    assert len(h.worker.calls) == 1


async def test_rejected_action_does_not_run(settings: Settings, tmp_path: Path) -> None:
    tools, db = executor(tmp_path)
    h = make_harness(
        settings,
        router=[plan("knowledge", tool_task="Block card CARD-10005")],
        worker=[tool_calls(("block_card", BLOCK))],
        synthesizer=["I did not block the card: you rejected the action [T1]."],
        tools=tools,
    )
    pause = (await h.turn("Block CARD-10005", principal=ADMIN))[-1]
    assert isinstance(pause, ApprovalEvent)
    result = final(await h.decide(False, principal=ADMIN, comment="wrong card"))
    [rejected] = result.tool_results
    assert (rejected.ok, rejected.approval) == (False, "rejected")
    assert "wrong card" in (rejected.error or "")
    assert db.card("CARD-10005")["status"] == "active"  # type: ignore[index]
    assert db.audit_log() == []  # never reached the server
    prompt = h.synthesizer.calls[0][-1].text
    assert 'status="rejected"' in prompt
    assert not result.answer.degraded  # a rejection is a decision, not a failure


async def test_expired_approval_counts_as_rejection(settings: Settings, tmp_path: Path) -> None:
    s = settings.model_copy(update={"tools": tool_settings(approval_ttl_s=60)})
    tools, db = executor(tmp_path, settings=s.tools)
    h = make_harness(
        s,
        router=[plan("knowledge", tool_task="Block card CARD-10005")],
        worker=[tool_calls(("block_card", BLOCK))],
        synthesizer=["The approval expired, so the card was not blocked [T1]."],
        tools=tools,
    )
    pause = (await h.turn("Block CARD-10005", principal=ADMIN))[-1]
    assert isinstance(pause, ApprovalEvent)
    # Five minutes pass (a clock is injected instead of sleeping).
    later = dt.datetime.now(dt.UTC) + dt.timedelta(minutes=5)
    h.service.clock = lambda: later
    result = final(await h.decide(True, principal=ADMIN))
    assert result.tool_results[0].approval == "rejected"
    assert "expired" in (result.tool_results[0].error or "")
    assert db.card("CARD-10005")["status"] == "active"  # type: ignore[index]


async def test_resume_without_a_pending_action_is_refused(
    settings: Settings, tmp_path: Path
) -> None:
    tools, _ = executor(tmp_path)
    h = make_harness(settings, tools=tools)
    with pytest.raises(ConflictError):
        await h.decide(True, principal=ADMIN)


async def test_other_users_cannot_decide(settings: Settings, tmp_path: Path) -> None:
    tools, db = executor(tmp_path)
    h = make_harness(
        settings,
        router=[plan("knowledge", tool_task="Block card CARD-10005")],
        worker=[tool_calls(("block_card", BLOCK))],
        tools=tools,
    )
    await h.turn("Block CARD-10005", principal=ADMIN)
    other_admin = user(Role.ADMIN, user_id="u-other-admin")
    with pytest.raises(ConflictError):  # threads are per user: there is nothing for them
        await h.decide(True, principal=other_admin)
    assert db.card("CARD-10005")["status"] == "active"  # type: ignore[index]
