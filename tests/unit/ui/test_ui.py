"""UI: the activity reducer, the API client, and a smoke test of the Streamlit script."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from bank_assistant.ui.activity import ActivityPanel, describe_filters
from bank_assistant.ui.client import ApiClient, ApiError
from bank_assistant.ui.render import safe

APP = Path(__file__).parents[3] / "src" / "bank_assistant" / "ui" / "app.py"


def activity(
    kind: str, node: str, message: str, status: str = "info", **data: Any
) -> dict[str, Any]:
    return {
        "event": "activity",
        "kind": kind,
        "node": node,
        "status": status,
        "message": message,
        "data": data,
    }


TURN: list[dict[str, Any]] = [
    activity("node", "begin_turn", "Load conversation memory started", "started"),
    activity("memory", "begin_turn", "Conversation loaded: 0 earlier messages"),
    activity("node", "begin_turn", "finished", "completed", duration_ms=1.2),
    activity("node", "supervisor", "Supervisor started", "started"),
    activity(
        "routing",
        "supervisor",
        "Intent: knowledge. Search incidents.",
        "completed",
        intent="knowledge",
    ),
    activity("node", "supervisor", "finished", "completed", duration_ms=1500.0),
    activity("node", "retrieval_agent", "started", "started"),
    activity(
        "retrieval",
        "retrieval_agent",
        "Searching (2 queries)",
        "started",
        queries=["pool", "salary day"],
    ),
    activity(
        "retrieval",
        "retrieval_agent",
        '"pool": 6 hits',
        hits=6,
        top_docs=["INC-2026-0004"],
        best_rerank=0.98,
    ),
    activity(
        "retrieval",
        "retrieval_agent",
        '"salary day": failed (timeout)',
        "failed",
        hits=0,
        error="timeout",
    ),
    {"event": "token", "text": "Pool "},
    activity(
        "validation",
        "response_agent",
        "Citations checked: 1 valid, 0 pointing to no source",
        "completed",
    ),
    {"event": "final", "message": "Pool [1].", "intent": "knowledge", "answer": {}},
]


def test_activity_panel_folds_a_turn() -> None:
    panel = ActivityPanel()
    for event in TURN[:7]:
        panel.apply(event)
    assert panel.state == "running"
    assert panel.active_node == "retrieval_agent"
    for event in TURN[7:]:
        panel.apply(event)
    assert panel.state == "completed"
    assert panel.active_node is None
    assert [(r.node, r.status) for r in panel.timeline] == [
        ("begin_turn", "completed"),
        ("supervisor", "completed"),
        ("retrieval_agent", "started"),
    ]
    assert panel.timeline[1].duration_ms == 1500.0
    assert panel.intent == "knowledge"
    pool, salary = panel.searches
    assert (pool.hits, pool.top_docs, pool.best_rerank) == (6, ["INC-2026-0004"], 0.98)
    assert salary.error == "timeout"
    assert panel.validation == [
        ("completed", "Citations checked: 1 valid, 0 pointing to no source")
    ]
    assert panel.tokens == 1
    assert panel.memory == ["Conversation loaded: 0 earlier messages"]


def test_panel_snapshot_round_trips() -> None:
    panel = ActivityPanel()
    for event in TURN:
        panel.apply(event)
    assert ActivityPanel.from_snapshot(json.loads(json.dumps(panel.snapshot()))) == panel


def test_error_event_marks_the_run_failed() -> None:
    panel = ActivityPanel()
    panel.apply({"event": "error", "message": "Search is unavailable."})
    assert panel.state == "failed"
    assert panel.errors == ["Search is unavailable."]


def test_filters_are_described_in_plain_words() -> None:
    flt = {
        "$and": [
            {"department": {"$in": ["payments", "risk_compliance"]}},
            {"document_type": {"$in": ["incident"]}},
            {"created_ts": {"$gte": 1765411200}},
            {"created_ts": {"$lt": 1797033600}},
        ]
    }
    assert describe_filters(flt) == (
        "department: payments, risk_compliance · type: incident · "
        "created from 2025-12-11 · created to 2026-12-11"
    )
    assert describe_filters(None) == ""


def test_dollar_signs_are_escaped_for_streamlit_markdown() -> None:
    assert safe("costs $5 and $in") == r"costs \$5 and \$in"


# --- client ---------------------------------------------------------------------------------------


def _sse(*events: tuple[str, dict[str, Any]]) -> bytes:
    lines = [": keep-alive\n"]
    for i, (name, data) in enumerate(events, start=1):
        lines.append(f"event: {name}\nid: {i}\ndata: {json.dumps(data)}\n\n")
    return "".join(lines).encode()


def make_client(handler: Any) -> ApiClient:
    return ApiClient("http://api", transport=httpx.MockTransport(handler))


def test_client_streams_sse_events_with_auth() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = _sse(
            ("token", {"type": "token", "text": "Hi"}),
            ("final", {"type": "final", "message": "Hi"}),
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    events = list(make_client(handler).stream_chat("tok", "c-1", "hello"))
    assert [e["event"] for e in events] == ["token", "final"]
    assert events[0]["text"] == "Hi"
    assert seen[0].headers["authorization"] == "Bearer tok"
    assert json.loads(seen[0].content) == {"message": "hello", "thread_id": "c-1"}


def test_client_skips_keep_alive_comments() -> None:
    # FastAPI sends ": ping" when a step is silent for 15 s. After an event with an id, httpx-sse
    # turns that comment into an event without data, which used to crash the chat page.
    first = b'event: activity\nid: 1\ndata: {"a": 1}\n\n'
    body = first + b": ping\n\n" + b'event: final\nid: 2\ndata: {"b": 2}\n\n'
    stream = {"content-type": "text/event-stream"}
    client = make_client(lambda _: httpx.Response(200, content=body, headers=stream))
    events = list(client.stream_chat("tok", "c-1", "hello"))
    assert [e["event"] for e in events] == ["activity", "final"]


def test_client_turns_problem_responses_into_api_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        problem = {"code": "conflict", "detail": "I'm still answering.", "retryable": True}
        return httpx.Response(
            409, json=problem, headers={"content-type": "application/problem+json"}
        )

    with pytest.raises(ApiError) as info:
        list(make_client(handler).stream_chat("tok", "c-1", "hello"))
    assert (info.value.status, info.value.code, info.value.message) == (
        409,
        "conflict",
        "I'm still answering.",
    )
    with pytest.raises(ApiError):
        make_client(handler).me("tok")


def test_client_reports_an_unreachable_api() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    client = make_client(handler)
    with pytest.raises(ApiError) as info:
        client.me("tok")
    assert info.value.code == "api_unreachable"
    assert client.health()["status"] == "unreachable"


# --- the Streamlit script ----------------------------------------------------------------------


ANSWER_ID = "01a2c254-e9fd-72bc-ac3d-0be272f10667"


class FakeApi:
    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.notes: list[dict[str, Any]] = []
        self.rated: list[tuple[str, str, list[str], str]] = []

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "checks": {}}

    def me(self, token: str) -> dict[str, Any]:
        return {
            "display_name": "Mei Lin",
            "role": "viewer",
            "clearance": "internal",
            "permissions": ["chat", "knowledge_search"],
        }

    def thread(self, token: str, thread_id: str) -> dict[str, Any]:
        return {"messages": [], "pending_action": None}

    def delete_thread(self, token: str, thread_id: str) -> None: ...

    def memories(self, token: str) -> dict[str, Any]:
        return {"enabled": True, "memories": self.notes}

    def forget(self, token: str, memory_id: str | None = None) -> None:
        self.notes = [n for n in self.notes if memory_id and n["id"] != memory_id]

    def rate(
        self,
        token: str,
        thread_id: str,
        answer_id: str,
        rating: str,
        reasons: list[str] | None = None,
        comment: str = "",
    ) -> None:
        self.rated.append((answer_id, rating, reasons or [], comment))
        if "too_long" in (reasons or []):  # as the real API does
            self.notes = [{"id": "answer-length", "kind": "preference", "text": "Shorter."}]

    def stream_chat(self, token: str, thread_id: str, message: str) -> Iterator[dict[str, Any]]:
        self.prompts.append(message)
        yield from TURN[:-1]
        yield {
            "event": "final",
            "answer_id": ANSWER_ID,
            "message": "Transfers fail because the pool is exhausted [1].",
            "intent": "knowledge",
            "answer": {
                "citations": [
                    {
                        "marker": 1,
                        "doc_id": "INC-2026-0004",
                        "title": "Salary Day Transfer Failures",
                        "section": "Root Cause",
                        "pages": "1",
                        "access_level": "internal",
                    }
                ],
                "notes": [],
                "unknown_markers": [],
            },
        }


@pytest.mark.usefixtures("static_app_settings")
def test_streamlit_app_signs_in_and_answers_with_sources() -> None:
    api = FakeApi()
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state["client_override"] = api
    at.run()
    assert at.button[0].label == "Sign in"
    at.button[0].click().run()
    assert not at.exception
    assert any("Mei Lin" in m.value for m in at.sidebar.markdown)

    at.chat_input[0].set_value("Why do transfers fail on salary day?").run()
    assert not at.exception
    assert api.prompts == ["Why do transfers fail on salary day?"]
    text = " ".join(m.value for m in at.markdown)
    assert "Transfers fail because the pool is exhausted [1]." in text
    assert "INC-2026-0004" in text  # the source listing
    assert "Retrieval agent" in text  # the activity panel's execution timeline
    assert "Citations checked" in text


# --- tools and approvals -----------------------------------------------------------------------

ACTION = {
    "id": "T1",
    "tool": "block_card",
    "title": "Block card",
    "args": {"card_id": "CARD-10007", "reason": "reported stolen"},
    "summary": 'Block card: card_id="CARD-10007", reason="reported stolen"',
    "step": 1,
    "requested_at": "2026-12-28T06:00:00+00:00",
}
TOOL_TURN: list[dict[str, Any]] = [
    activity("node", "tool_agent", "Tool agent started", "started"),
    activity("tool", "tool_agent", "Working on: block CARD-10007", "started", task="block"),
    activity(
        "tool", "tool_agent", "Calling Get card", "started", id="T0", tool="get_card", args="x"
    ),
    activity(
        "tool",
        "tool_agent",
        "Get card returned (T0, 12 ms)",
        "completed",
        id="T0",
        tool="get_card",
        ok=True,
        duration_ms=12.0,
    ),
    activity(
        "tool",
        "tool_agent",
        "Approval needed: Block card",
        id="T1",
        tool="block_card",
        approval="requested",
    ),
    {"event": "approval", "action": ACTION, "expires_at": "2026-12-28T06:15:00+00:00"},
]


def test_panel_tracks_tool_calls_and_pauses_for_approval() -> None:
    panel = ActivityPanel(state="running")
    for event in TOOL_TURN:
        panel.apply(event)
    assert panel.state == "paused"
    assert panel.tools == ["Working on: block CARD-10007"]
    assert [(r.id, r.tool, r.status) for r in panel.tool_calls] == [
        ("T0", "get_card", "completed"),
        ("T1", "block_card", "awaiting approval"),
    ]
    assert panel.tool_calls[0].duration_ms == 12.0
    assert panel.approval == ACTION
    restored = ActivityPanel.from_snapshot(panel.snapshot())
    assert restored.tool_calls == panel.tool_calls

    panel.apply(
        activity(
            "tool", "approval", "Block card returned (T1, 900 ms)", "completed",
            id="T1", tool="block_card", ok=True, duration_ms=900.0,
        )
    )  # fmt: skip
    panel.apply({"event": "final", "message": "Blocked [T1].", "answer": {}})
    assert panel.tool_calls[1].status == "completed"
    assert panel.approval is None
    assert panel.state == "completed"


class ApprovingApi(FakeApi):
    def __init__(self) -> None:
        super().__init__()
        self.decisions: list[tuple[bool, str]] = []

    def stream_chat(self, token: str, thread_id: str, message: str) -> Iterator[dict[str, Any]]:
        self.prompts.append(message)
        yield from TOOL_TURN

    def stream_decision(
        self, token: str, thread_id: str, approved: bool, comment: str = ""
    ) -> Iterator[dict[str, Any]]:
        self.decisions.append((approved, comment))
        yield {
            "event": "final",
            "message": "Card CARD-10007 is now blocked [T1].",
            "intent": "knowledge",
            "answer": {
                "citations": [],
                "tool_citations": [
                    {"marker": "T1", "tool": "block_card", "title": "Block card", "ok": True}
                ],
                "notes": [],
                "unknown_markers": [],
            },
        }


@pytest.mark.usefixtures("static_app_settings")
def test_streamlit_app_asks_for_approval_then_continues() -> None:
    api = ApprovingApi()
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state["client_override"] = api
    at.run()
    at.button[0].click().run()

    at.chat_input[0].set_value("Block CARD-10007, it was stolen").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Approval needed" in text
    assert "CARD-10007" in text
    assert at.chat_input[0].disabled  # no new message while the action waits
    assert api.decisions == []

    at.text_input(key="approval_comment").set_value("confirmed with the customer")
    next(b for b in at.button if b.label == "Approve").click().run()
    assert not at.exception
    assert api.decisions == [(True, "confirmed with the customer")]
    text = " ".join(m.value for m in at.markdown)
    assert "Card CARD-10007 is now blocked [T1]." in text
    assert "Approval needed" not in text
    assert not at.chat_input[0].disabled


# --- research ------------------------------------------------------------------------------

PROGRAM = 'docs = list_documents(type="incident")\nfor d in docs:\n    collect(d["doc_id"])'
RESEARCH_TURN: list[dict[str, Any]] = [
    activity(
        "node",
        "research_agent",
        "Research agent started",
        "started",
        label="Research agent",
        task_id="a",
    ),
    activity("research", "research_agent", "Researching: recurring causes", "started"),
    activity(
        "node",
        "research_agent/plan",
        "started",
        "started",
        label="Research · write exploration program",
        task_id="p",
    ),
    activity(
        "research", "research_agent", "Program written: list incidents", "completed", code=PROGRAM
    ),
    activity(
        "node", "research_agent/plan", "finished", "completed", duration_ms=900.0, task_id="p"
    ),
    activity(
        "research",
        "research_agent",
        "Exploration selected 8 sections from 4 documents",
        "completed",
        notes=["4 incidents", "connection_pool_exhaustion: 2"],
    ),
    # Two batches run in parallel: the same node twice, told apart by task id.
    activity(
        "node",
        "research_agent/analyze",
        "started",
        "started",
        label="Research · analyse batch",
        task_id="b1",
    ),
    activity(
        "node",
        "research_agent/analyze",
        "started",
        "started",
        label="Research · analyse batch",
        task_id="b2",
    ),
    activity(
        "node", "research_agent/analyze", "finished", "completed", duration_ms=1200.0, task_id="b2"
    ),
    activity(
        "node", "research_agent/analyze", "finished", "failed", duration_ms=300.0, task_id="b1"
    ),
    activity("research", "research_agent", "Report: 3 findings citing 6 sections", "completed"),
    activity("node", "research_agent", "finished", "completed", duration_ms=5000.0, task_id="a"),
]


def test_panel_folds_research_steps_and_parallel_batches() -> None:
    panel = ActivityPanel()
    for event in RESEARCH_TURN[:8]:
        panel.apply(event)
    assert panel.active_node == "research_agent/analyze"
    for event in RESEARCH_TURN[8:10]:
        panel.apply(event)
    assert panel.active_node == "research_agent"  # back to the enclosing node

    batches = [r for r in panel.timeline if r.node == "research_agent/analyze"]
    assert [(r.task_id, r.status, r.duration_ms) for r in batches] == [
        ("b1", "failed", 300.0),
        ("b2", "completed", 1200.0),
    ]
    assert batches[0].nested
    assert batches[0].label == "Research · analyse batch"

    for event in RESEARCH_TURN[10:]:
        panel.apply(event)
    assert panel.research_code == PROGRAM
    assert panel.research_notes == ["4 incidents", "connection_pool_exhaustion: 2"]
    assert panel.research[-1] == ("completed", "Report: 3 findings citing 6 sections")
    restored = ActivityPanel.from_snapshot(panel.snapshot())
    assert restored.research == panel.research
    assert restored.timeline[1].title == "Research · write exploration program"


class ResearchApi(FakeApi):
    def stream_chat(self, token: str, thread_id: str, message: str) -> Iterator[dict[str, Any]]:
        self.prompts.append(message)
        yield from RESEARCH_TURN
        yield {
            "event": "final",
            "message": "Pool exhaustion recurred [1].",
            "intent": "knowledge",
            "answer": {},
        }


@pytest.mark.usefixtures("static_app_settings")
def test_streamlit_app_shows_the_research_section() -> None:
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state["client_override"] = ResearchApi()
    at.run()
    at.button[0].click().run()
    at.chat_input[0].set_value("What were the recurring causes?").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Research agent" in text
    assert "recursive exploration" in text
    assert "Report: 3 findings citing 6 sections" in text
    assert "Research · analyse batch" in text
    assert any(c.value == PROGRAM for c in at.code)
    captions = " ".join(c.value for c in at.caption).replace("\\_", "_")
    assert "connection_pool_exhaustion: 2" in captions


# --- guardrails ----------------------------------------------------------------------------


def test_panel_lists_guard_decisions() -> None:
    panel = ActivityPanel()
    panel.apply(activity("guard", "input_guard", "Input check passed", "completed"))
    panel.apply(
        activity("guard", "retrieval_agent", "Quarantined 1 item(s): MTG-PAY-2026-03", "failed")
    )
    assert panel.guards == [
        ("completed", "Input check passed"),
        ("failed", "Quarantined 1 item(s): MTG-PAY-2026-03"),
    ]
    assert ActivityPanel.from_snapshot(panel.snapshot()).guards == panel.guards


class GuardedApi(FakeApi):
    def stream_chat(self, token: str, thread_id: str, message: str) -> Iterator[dict[str, Any]]:
        self.prompts.append(message)
        yield {"event": "token", "text": "It lasted 9 hours"}
        yield activity(
            "guard", "output_guard", "Unsupported claims found", "failed", reset_draft=True
        )
        yield {"event": "token", "text": "It lasted 41 minutes [1]."}
        yield {
            "event": "final",
            "message": "It lasted 41 minutes [1].",
            "intent": "knowledge",
            "answer": {
                "citations": [],
                "notes": [],
                "unknown_markers": [],
                "validation": {
                    "status": "regenerated",
                    "grounded": True,
                    "issues": [],
                    "unsupported": [],
                    "regenerations": 1,
                },
            },
        }


@pytest.mark.usefixtures("static_app_settings")
def test_streamlit_app_shows_the_validation_verdict() -> None:
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state["client_override"] = GuardedApi()
    at.run()
    at.button[0].click().run()
    at.chat_input[0].set_value("How long did it last?").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "It lasted 41 minutes [1]." in text
    assert "9 hours" not in text  # the rejected draft is gone
    assert "Unsupported claims found" in text  # the Guardrails section of the panel
    assert "rewritten after a failed check" in text  # st.badge renders as a Markdown badge


# --- resilience ----------------------------------------------------------------------------


def test_panel_lists_resilience_decisions() -> None:
    panel = ActivityPanel()
    panel.apply(activity("resilience", "resilience", "Injected fault: retrieval.dense", "failed"))
    panel.apply(activity("resilience", "supervisor", "Time budget nearly used", "failed"))
    assert [m for _, m in panel.resilience] == [
        "Injected fault: retrieval.dense",
        "Time budget nearly used",
    ]
    assert ActivityPanel.from_snapshot(panel.snapshot()).resilience == panel.resilience


class OperatorApi(FakeApi):
    def __init__(self) -> None:
        super().__init__()
        self.faults = ""
        self.resets = 0

    def health(self) -> dict[str, Any]:
        circuits = {"retrieval.dense": "open"} if self.faults else {}
        return {"status": "degraded" if self.faults else "ok", "checks": {}, "circuits": circuits}

    def me(self, token: str) -> dict[str, Any]:
        return {
            "display_name": "Aisha Khan",
            "role": "admin",
            "clearance": "restricted",
            "permissions": ["chat", "knowledge_search", "operate"],
        }

    def resilience(self, token: str) -> dict[str, Any]:
        open_ = bool(self.faults)
        return {
            "breakers": [
                {
                    "name": "retrieval.dense",
                    "label": "dense index",
                    "state": "open" if open_ else "closed",
                    "consecutive_failures": 3 if open_ else 0,
                    "total_failures": 3 if open_ else 0,
                    "rejected": 2 if open_ else 0,
                    "retry_in_s": 20.0 if open_ else 0.0,
                    "last_error": None,
                }
            ],
            "faults": self.faults,
            "fault_hits": {},
            "fault_injection_allowed": True,
            "catalog": {"retrieval.dense": "Dense index down: keyword (sparse) search only"},
        }

    def set_faults(self, token: str, faults: str) -> dict[str, Any]:
        self.faults = faults
        return self.resilience(token)

    def clear_faults(self, token: str) -> dict[str, Any]:
        self.faults = ""
        return self.resilience(token)

    def feedback_summary(self, token: str) -> dict[str, Any]:
        return {
            "total": 4,
            "up": 3,
            "down": 1,
            "satisfaction": 0.75,
            "reasons": {"too_long": 1},
            "documents": {"POL-OPS-001": 1},
            "recent_down": [{"question": "What is a SEV1?", "comment": "rambling"}],
        }

    def reset_breakers(self, token: str) -> dict[str, Any]:
        self.resets += 1
        return self.resilience(token)


@pytest.mark.usefixtures("static_app_settings")
def test_viewers_do_not_see_the_drills() -> None:
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state["client_override"] = FakeApi()
    at.run()
    at.button[0].click().run()
    assert not at.exception
    assert not any("Resilience drills" in e.label for e in at.expander)


@pytest.mark.usefixtures("static_app_settings")
def test_an_operator_starts_and_resets_a_drill_from_the_sidebar() -> None:
    api = OperatorApi()
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state["client_override"] = api
    at.run()
    at.button[0].click().run()
    assert any(e.label == "Resilience drills" for e in at.expander)
    at.multiselect[0].select("retrieval.dense").run()
    next(b for b in at.button if b.label == "Apply").click().run()
    assert not at.exception
    assert api.faults == "retrieval.dense"
    assert any(e.label == "Resilience drills (1 active)" for e in at.expander)
    captions = " ".join(c.value for c in at.caption)
    assert "dense index: open" in captions
    assert "retrieval.dense: open" in captions  # the health line under the sidebar
    next(b for b in at.button if b.label == "Reset").click().run()
    assert api.faults == ""
    assert api.resets == 1


# --- feedback and saved notes ----------------------------------------------------------------


@pytest.mark.usefixtures("static_app_settings")
def test_a_thumbs_down_is_sent_and_then_explained() -> None:
    api = FakeApi()
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state["client_override"] = api
    at.run()
    at.button[0].click().run()
    at.chat_input[0].set_value("Why do transfers fail?").run()
    at.feedback[0].set_value(0).run()
    assert not at.exception
    assert api.rated == [(ANSWER_ID, "down", [], "")]  # counts even without details
    at.run()
    assert len(api.rated) == 1  # a re-run does not send it again
    at.pills[0].set_value(["too_long"])
    next(b for b in at.button if b.label == "Send details").click().run()
    assert not at.exception
    assert api.rated[-1] == (ANSWER_ID, "down", ["too_long"], "")
    # The sidebar shows the new note at once, not after the next click.
    assert any(e.label == "What I remember (1)" for e in at.expander)


@pytest.mark.usefixtures("static_app_settings")
def test_saved_notes_are_listed_and_can_be_forgotten() -> None:
    api = FakeApi()
    api.notes = [{"id": "a1", "text": "Prefers bullets."}, {"id": "b2", "text": "In cards."}]
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state["client_override"] = api
    at.run()
    at.button[0].click().run()
    assert any(e.label == "What I remember (2)" for e in at.expander)
    at.button(key="forget-a1").click().run()
    assert not at.exception
    assert [n["id"] for n in api.notes] == ["b2"]
    at.button(key="forget-all").click().run()
    assert api.notes == []
    assert any(e.label == "What I remember (0)" for e in at.expander)


@pytest.mark.usefixtures("static_app_settings")
def test_operators_see_what_badly_rated_answers_have_in_common() -> None:
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state["client_override"] = OperatorApi()
    at.run()
    at.button[0].click().run()
    at.toggle(key="show-ratings").set_value(True).run()
    assert not at.exception
    assert at.metric[0].value == "75%"
    captions = " ".join(c.value for c in at.caption)
    assert "Too long: 1" in captions
    assert "POL-OPS-001 (1)" in captions
