"""The HTTP API end to end: real app, real middleware and auth, graph with scripted LLMs."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from bank_assistant.api.app import create_app
from bank_assistant.api.deps import require
from bank_assistant.auth.principal import Permission, Principal, Role
from bank_assistant.config import BucketSpec, RateLimitSettings, Settings
from bank_assistant.errors import AuthorizationError
from bank_assistant.feedback.service import FeedbackService
from bank_assistant.graph.service import ChatService
from tests.unit.graph.harness import FakeRetriever, Harness, ev, make_harness, plan
from tests.unit.memory.support import user_memory

VIEWER = {"Authorization": "Bearer dev-token-mei"}
ANALYST = {"Authorization": "Bearer dev-token-ruwan"}


@asynccontextmanager
async def api_client(settings: Settings, harness: Harness) -> AsyncIterator[httpx.AsyncClient]:
    @asynccontextmanager
    async def factory(_settings: Settings) -> AsyncIterator[ChatService]:
        yield harness.service

    app = create_app(settings, assistant_factory=factory)
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        yield client


def parse_sse(body: str) -> list[dict[str, Any]]:
    events = []
    for block in body.strip().split("\n\n"):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            if line.startswith(":"):
                continue  # keep-alive comment
            name, _, value = line.partition(": ")
            fields[name] = value
        if "data" in fields:
            events.append(
                {"event": fields.get("event"), "id": fields.get("id"), **json.loads(fields["data"])}
            )
    return events


def answering_harness(settings: Settings, answers: int = 1) -> Harness:
    return make_harness(
        settings,
        router=[plan("knowledge", "salary day")] * answers,
        synthesizer=["Pool exhaustion [1]."] * answers,
        retriever=FakeRetriever(default=[ev("INC-2026-0004")]),
    )


async def test_health_endpoints(settings: Settings) -> None:
    h = answering_harness(settings)

    async def ok() -> None: ...

    async def down() -> None:
        raise ConnectionError("unreachable")

    h.service.health_checks = {"checkpointer": ok}
    async with api_client(settings, h) as client:
        assert (await client.get("/health/live")).json()["status"] == "ok"
        ready = await client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["checks"] == {"checkpointer": "ok", "identity_provider": "ok"}
        # A search index down degrades answers but does not stop them: still ready (200),
        # so the orchestrator does not pull every replica for a shared outage.
        h.service.health_checks["vector_store"] = down
        degraded = await client.get("/health/ready")
        assert degraded.status_code == 200
        assert degraded.json()["status"] == "degraded"
        assert degraded.json()["checks"]["vector_store"] == "error: ConnectionError"
        # Without conversation state no turn can work: not ready.
        h.service.health_checks["checkpointer"] = down
        not_ready = await client.get("/health/ready")
        assert not_ready.status_code == 503
        assert not_ready.json()["status"] == "down"


@pytest.mark.parametrize(
    "headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic x"}]
)
async def test_requests_without_a_valid_token_are_rejected(
    settings: Settings, headers: dict[str, str]
) -> None:
    async with api_client(settings, answering_harness(settings)) as client:
        response = await client.get("/v1/me", headers=headers)
    assert response.status_code == 401
    assert response.headers["content-type"] == "application/problem+json"
    assert response.headers["www-authenticate"].startswith("Bearer")
    assert response.json()["code"] == "unauthenticated"


async def test_me_reports_role_and_clearance(settings: Settings) -> None:
    async with api_client(settings, answering_harness(settings)) as client:
        body = (await client.get("/v1/me", headers=ANALYST)).json()
    assert body["display_name"] == "Ruwan Silva"
    assert body["role"] == "analyst"
    assert body["clearance"] == "confidential"
    assert "mcp_tools" in body["permissions"]


async def test_chat_stream_emits_activity_tokens_and_a_final_event(settings: Settings) -> None:
    h = answering_harness(settings)
    async with api_client(settings, h) as client:
        response = await client.post(
            "/v1/chat/stream",
            json={"message": "Why do transfers fail?", "thread_id": "c-1"},
            headers={**VIEWER, "X-Request-ID": "req-abc-12345"},
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-request-id"] == "req-abc-12345"
    events = parse_sse(response.text)
    assert [int(e["id"]) for e in events] == list(range(1, len(events) + 1))
    assert events[-1]["event"] == "final"
    assert events[-1]["message"] == "Pool exhaustion [1]."
    assert events[-1]["request_id"] == "req-abc-12345"
    assert events[-1]["answer"]["citations"][0]["doc_id"] == "INC-2026-0004"
    tokens = "".join(e["text"] for e in events if e["event"] == "token")
    assert tokens == "Pool exhaustion [1]."
    nodes = [(e["node"], e["status"]) for e in events if e.get("kind") == "node"]
    assert nodes[0] == ("begin_turn", "started")
    assert ("retrieval_agent", "completed") in nodes
    assert any(e.get("kind") == "validation" for e in events)
    assert h.retriever.calls[0][1].value == "internal"  # viewer clearance from the token


@pytest.mark.parametrize(
    "payload",
    [
        {"message": "", "thread_id": "c-1"},
        {"message": "hi", "thread_id": "../other-user"},
        {"message": "hi", "thread_id": "c-1", "role": "admin"},  # unknown fields are refused
        {"message": "x" * 4001, "thread_id": "c-1"},
    ],
)
async def test_invalid_chat_requests_get_a_problem_response(
    settings: Settings, payload: dict[str, str]
) -> None:
    async with api_client(settings, answering_harness(settings)) as client:
        response = await client.post("/v1/chat/stream", json=payload, headers=VIEWER)
    assert response.status_code == 422
    assert response.headers["content-type"] == "application/problem+json"
    body = response.json()
    assert body["code"] == "invalid_request"
    assert "x" * 50 not in response.text  # the input is not echoed back


async def test_second_turn_on_a_busy_thread_is_a_conflict(settings: Settings) -> None:
    h = answering_harness(settings)
    async with h.service.turn_locks.hold("u-mei::c-1"), api_client(settings, h) as client:
        response = await client.post(
            "/v1/chat/stream", json={"message": "hi", "thread_id": "c-1"}, headers=VIEWER
        )
    assert response.status_code == 409
    assert response.json()["detail"].startswith("I'm still answering")


async def test_non_streaming_chat_and_conversation_history(settings: Settings) -> None:
    async with api_client(settings, answering_harness(settings)) as client:
        reply = await client.post(
            "/v1/chat", json={"message": "Why?", "thread_id": "c-9"}, headers=VIEWER
        )
        assert reply.status_code == 200
        assert reply.json()["message"] == "Pool exhaustion [1]."

        history = (await client.get("/v1/threads/c-9/messages", headers=VIEWER)).json()
        assert [m["role"] for m in history["messages"]] == ["user", "assistant"]
        assert history["messages"][1]["sources"][0]["doc_id"] == "INC-2026-0004"
        # Another user asking for the same thread id sees nothing.
        other = (await client.get("/v1/threads/c-9/messages", headers=ANALYST)).json()
        assert other["messages"] == []

        assert (await client.delete("/v1/threads/c-9", headers=VIEWER)).status_code == 204
        after = (await client.get("/v1/threads/c-9/messages", headers=VIEWER)).json()
        assert after["messages"] == []


async def test_failed_turn_maps_to_a_problem_on_the_json_endpoint(settings: Settings) -> None:
    h = answering_harness(settings)

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("graph exploded")

    h.service.graph.astream = broken  # type: ignore[method-assign]
    async with api_client(settings, h) as client:
        response = await client.post(
            "/v1/chat", json={"message": "Why?", "thread_id": "c-1"}, headers=VIEWER
        )
    assert response.status_code == 503
    assert response.json()["code"] == "internal_error"


async def test_oversized_bodies_and_unknown_routes(settings: Settings) -> None:
    async with api_client(settings, answering_harness(settings)) as client:
        big = await client.post(
            "/v1/chat/stream",
            content=b"{" + b" " * 70_000 + b"}",
            headers={**VIEWER, "Content-Type": "application/json"},
        )
        assert big.status_code == 413
        missing = await client.get("/v1/nope", headers=VIEWER)
    assert missing.status_code == 404
    assert missing.headers["content-type"] == "application/problem+json"
    assert missing.headers["x-content-type-options"] == "nosniff"


async def test_rate_limit_returns_429_with_retry_after(settings: Settings) -> None:
    tight = BucketSpec(capacity=3, per_minute=1)
    roles = ("viewer", "analyst", "admin")
    settings = settings.model_copy(
        update={"rate_limit": RateLimitSettings(buckets=dict.fromkeys(roles, tight))}
    )
    turn = {"message": "Why?", "thread_id": "c-1"}
    async with api_client(settings, answering_harness(settings)) as client:
        first = await client.get("/v1/me", headers=VIEWER)  # a read costs 0.1
        assert first.headers["X-RateLimit-Limit"] == "3"
        assert first.headers["X-RateLimit-Remaining"] == "2"  # 2.9 left, shown rounded down
        for _ in range(2):  # two turns: 0.9 left
            assert (await client.post("/v1/chat", json=turn, headers=VIEWER)).status_code == 200
        refused = await client.post("/v1/chat", json=turn, headers=VIEWER)
    assert refused.status_code == 429
    assert refused.headers["content-type"] == "application/problem+json"
    assert int(refused.headers["Retry-After"]) >= 1
    assert refused.json()["code"] == "rate_limited"


def test_permission_guard() -> None:
    viewer = Principal(user_id="u", username="u", role=Role.VIEWER)
    assert require(Permission.CHAT)(viewer) is viewer
    with pytest.raises(AuthorizationError):
        require(Permission.ADMIN_TOOLS)(viewer)


# --- human in the loop -------------------------------------------------------------------------

ADMIN = {"Authorization": "Bearer dev-token-aisha"}


async def test_approval_flow_over_http(settings: Settings, tmp_path: Path) -> None:
    from tests.fakes import tool_calls
    from tests.unit.tools.support import executor

    tools, db = executor(tmp_path)
    block = {"card_id": "CARD-10009", "reason": "reported stolen by the customer"}
    h = make_harness(
        settings,
        router=[plan("knowledge", tool_task="Block card CARD-10009")],
        worker=[tool_calls(("block_card", block))],
        synthesizer=["Card CARD-10009 is blocked [T1]."],
        tools=tools,
    )
    async with api_client(settings, h) as client:
        # Nothing is pending yet: a decision is a conflict, refused before any stream.
        early = await client.post(
            "/v1/threads/c-1/approval", json={"approved": True}, headers=ADMIN
        )
        assert early.status_code == 409

        response = await client.post(
            "/v1/chat/stream",
            json={"message": "Block CARD-10009", "thread_id": "c-1"},
            headers=ADMIN,
        )
        events = parse_sse(response.text)
        assert events[-1]["event"] == "approval"
        assert events[-1]["action"]["args"] == block
        assert db.card("CARD-10009")["status"] == "active"  # type: ignore[index]

        thread = (await client.get("/v1/threads/c-1/messages", headers=ADMIN)).json()
        assert thread["pending_action"]["tool"] == "block_card"
        blocked = await client.post(
            "/v1/chat/stream", json={"message": "hi", "thread_id": "c-1"}, headers=ADMIN
        )
        assert blocked.status_code == 409
        # The body carries only the decision; extra fields (a different action) are refused.
        forged = await client.post(
            "/v1/threads/c-1/approval",
            json={"approved": True, "args": {"card_id": "CARD-10001"}},
            headers=ADMIN,
        )
        assert forged.status_code == 422

        resumed = await client.post(
            "/v1/threads/c-1/approval", json={"approved": True}, headers=ADMIN
        )
        final_event = parse_sse(resumed.text)[-1]
        assert final_event["event"] == "final"
        assert final_event["tool_results"][0]["approval"] == "approved"
        assert final_event["answer"]["tool_citations"][0]["marker"] == "T1"
        assert db.card("CARD-10009")["status"] == "blocked"  # type: ignore[index]
        thread = (await client.get("/v1/threads/c-1/messages", headers=ADMIN)).json()
        assert thread["pending_action"] is None
        assert thread["messages"][-1]["sources"][0]["marker"] == "T1"


# --- operations (ADR 010) ------------------------------------------------------------------------

ADMIN = {"Authorization": "Bearer dev-token-aisha"}


def drill_harness(settings: Settings) -> Harness:
    from bank_assistant.resilience.breaker import BreakerBoard
    from bank_assistant.resilience.faults import FaultInjector
    from bank_assistant.resilience.guard import Resilience

    r = Resilience(BreakerBoard(failure_threshold=1, recovery_s=60), FaultInjector())
    return make_harness(
        settings,
        resilience=r,
        router=[plan("knowledge", "salary day")],
        synthesizer=["Pool exhaustion [1]."],
        retriever=FakeRetriever(default=[ev("INC-2026-0004")]),
    )


async def test_only_operators_see_or_change_the_drills(settings: Settings) -> None:
    async with api_client(settings, drill_harness(settings)) as client:
        for headers in (VIEWER, ANALYST):
            assert (await client.get("/v1/ops/resilience", headers=headers)).status_code == 403
            denied = await client.put("/v1/ops/faults", json={"faults": "mcp"}, headers=headers)
            assert denied.status_code == 403
        status = (await client.get("/v1/ops/resilience", headers=ADMIN)).json()
        assert status["fault_injection_allowed"] is True
        assert status["faults"] == ""
        assert "retrieval.dense" in status["catalog"]


async def test_an_operator_runs_a_drill_and_health_shows_it(settings: Settings) -> None:
    h = drill_harness(settings)
    async with api_client(settings, h) as client:
        bad = await client.put("/v1/ops/faults", json={"faults": "pinecon"}, headers=ADMIN)
        assert bad.status_code == 422
        assert "unknown fault target" in bad.json()["detail"]

        ok = await client.put("/v1/ops/faults", json={"faults": "llm.router"}, headers=ADMIN)
        assert ok.json()["faults"] == "llm.router"
        payload = {"message": "Why did transfers fail on salary day?", "thread_id": "t1"}
        await client.post("/v1/chat", json=payload, headers=VIEWER)

        status = (await client.get("/v1/ops/resilience", headers=ADMIN)).json()
        assert status["fault_hits"] == {"llm.router": 1}
        [router] = [b for b in status["breakers"] if b["name"] == "llm.router.primary"]
        assert router["state"] == "open"
        ready = await client.get("/health/ready")
        assert ready.status_code == 200  # degraded, still serving
        assert ready.json()["status"] == "degraded"
        assert ready.json()["circuits"] == {"llm.router.primary": "open"}

        await client.delete("/v1/ops/faults", headers=ADMIN)
        reset = (await client.post("/v1/ops/breakers/reset", headers=ADMIN)).json()
        assert reset["faults"] == ""
        assert all(b["state"] == "closed" for b in reset["breakers"])
        assert (await client.get("/health/ready")).json()["status"] == "ok"


async def test_fault_injection_is_refused_in_production(settings: Settings) -> None:
    from bank_assistant.resilience.faults import FaultInjector

    h = drill_harness(settings)
    h.service.resilience.faults = FaultInjector(enabled=False)  # what prod builds
    async with api_client(settings, h) as client:
        refused = await client.put("/v1/ops/faults", json={"faults": "mcp"}, headers=ADMIN)
        assert refused.status_code == 403
        status = (await client.get("/v1/ops/resilience", headers=ADMIN)).json()
        assert status["fault_injection_allowed"] is False
        assert status["catalog"] == {}


def test_prod_settings_reject_faults() -> None:
    from pydantic import ValidationError

    from bank_assistant.config import Environment, ResilienceSettings

    with pytest.raises(ValidationError, match="dev/test only"):
        Settings(
            environment=Environment.PROD,
            resilience=ResilienceSettings(faults="mcp"),
            auth={"provider": "keycloak"},  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError, match="unknown fault target"):
        ResilienceSettings(faults="nope")


# --- feedback and long-term memory -------------------------------------------------------------


def remembering_harness(settings: Settings) -> Harness:
    notes = user_memory()
    return make_harness(
        settings,
        router=[plan("knowledge", "salary day")],
        synthesizer=["Pool exhaustion [1]."],
        retriever=FakeRetriever(default=[ev("INC-2026-0004")]),
        notes=notes,
        feedback=FeedbackService(notes.store, memory=notes),
    )


async def test_rating_an_answer_reaches_the_reviewers(settings: Settings) -> None:
    async with api_client(settings, remembering_harness(settings)) as client:
        chat = {"message": "Why do transfers fail?", "thread_id": "c-1"}
        answer = (await client.post("/v1/chat", json=chat, headers=VIEWER)).json()
        vote = {
            "thread_id": "c-1",
            "answer_id": answer["answer_id"],
            "rating": "down",
            "reasons": ["outdated", "too_long"],
        }
        assert (await client.post("/v1/feedback", json=vote, headers=VIEWER)).status_code == 200
        # Someone else, or a made-up answer: not found, without saying which.
        assert (await client.post("/v1/feedback", json=vote, headers=ANALYST)).status_code == 404
        # The client cannot supply the answer text.
        forged = {**vote, "answer": "something else"}
        assert (await client.post("/v1/feedback", json=forged, headers=VIEWER)).status_code == 422
        assert (await client.get("/v1/ops/feedback", headers=VIEWER)).status_code == 403
        summary = (await client.get("/v1/ops/feedback", headers=ADMIN)).json()
        assert (summary["down"], summary["satisfaction"]) == (1, 0.0)
        assert summary["documents"] == {"INC-2026-0004": 1}
        assert "u-mei" not in json.dumps(summary)  # reviewers see what, not who
        notes = (await client.get("/v1/memories", headers=VIEWER)).json()
        assert [n["text"] for n in notes["memories"]] == ["Prefers short, direct answers."]


async def test_users_manage_only_their_own_notes(settings: Settings) -> None:
    h = remembering_harness(settings)
    first = await h.notes.save("u-mei", "fact", "Works in cards.")
    await h.notes.save("u-mei", "fact", "Preparing the audit.")
    async with api_client(settings, h) as client:
        assert (await client.get("/v1/memories", headers=ANALYST)).json()["memories"] == []
        path = f"/v1/memories/{first.id}"
        assert (await client.delete(path, headers=ANALYST)).status_code == 404
        assert (await client.delete(path, headers=VIEWER)).status_code == 204
        assert len((await client.get("/v1/memories", headers=VIEWER)).json()["memories"]) == 1
        assert (await client.delete("/v1/memories", headers=VIEWER)).status_code == 204
        assert (await client.get("/v1/memories", headers=VIEWER)).json()["memories"] == []


async def test_memory_can_be_switched_off(settings: Settings) -> None:
    async with api_client(settings, answering_harness(settings)) as client:
        body = (await client.get("/v1/memories", headers=VIEWER)).json()
        assert body == {"enabled": False, "memories": []}
        assert (await client.delete("/v1/memories", headers=VIEWER)).status_code == 404
