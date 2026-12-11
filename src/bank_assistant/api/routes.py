"""HTTP routes.

    GET    /health/live                     process is up (no auth; for the orchestrator)
    GET    /health/ready                    dependencies reachable (no auth; 503 if not)
    GET    /v1/me                           who am I, what may I do
    POST   /v1/chat/stream                  one turn, streamed as Server-Sent Events
    POST   /v1/chat                         one turn, single JSON response
    GET    /v1/threads/{thread_id}/messages conversation history
    DELETE /v1/threads/{thread_id}          forget a conversation

SSE stream: ``event: activity | token | final | error``, ``data:`` the event as JSON, ``id:`` a
sequence number. ``final`` is authoritative; tokens are a draft (ADR 009). The server sends
keep-alive comments every 15 s so proxies do not close an idle stream. If the client
disconnects, the turn is cancelled.

Every /v1 call spends from the caller's token bucket (a chat turn costs 1, reads 0.1) and
reports what is left in ``X-RateLimit-Limit`` / ``X-RateLimit-Remaining``; over the limit the
answer is 429 with ``Retry-After``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Request, Response
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent

from bank_assistant import __version__
from bank_assistant.api.deps import (
    ChatRequestDep,
    PrincipalDep,
    RateLimit,
    RequestIdDep,
    ServiceDep,
)
from bank_assistant.api.errors import problem_response
from bank_assistant.api.schemas import (
    THREAD_ID_PATTERN,
    HealthResponse,
    MeResponse,
    MessageOut,
    ThreadMessages,
)
from bank_assistant.errors import AppError, ConflictError
from bank_assistant.graph.service import ErrorEvent, FinalEvent

ThreadIdPath = Annotated[str, Path(pattern=THREAD_ID_PATTERN)]

health = APIRouter(tags=["health"])
v1 = APIRouter(prefix="/v1")
_chat_limit = [Depends(RateLimit("chat"))]
_read_limit = [Depends(RateLimit("read"))]


@health.get("/health/live", response_model=HealthResponse)
async def live() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@health.get("/health/ready", response_model=HealthResponse)
async def ready(request: Request) -> JSONResponse:
    service = getattr(request.app.state, "service", None)
    if service is None:
        body = HealthResponse(status="starting", version=__version__)
        return JSONResponse(body.model_dump(), status_code=503)
    checks = await service.health()
    try:
        async with asyncio.timeout(3.0):
            checks["identity_provider"] = await request.app.state.auth.health()
    except Exception as exc:
        checks["identity_provider"] = f"error: {type(exc).__name__}"
    ok = all(v == "ok" for v in checks.values())
    body = HealthResponse(status="ok" if ok else "degraded", version=__version__, checks=checks)
    return JSONResponse(body.model_dump(), status_code=200 if ok else 503)


@v1.get("/me", response_model=MeResponse, tags=["identity"], dependencies=_read_limit)
async def me(principal: PrincipalDep) -> MeResponse:
    return MeResponse(
        user_id=principal.user_id,
        username=principal.username,
        display_name=principal.name,
        role=principal.role.value,
        department=principal.department.value if principal.department else None,
        clearance=principal.clearance.value,
        permissions=sorted(p.value for p in principal.policy.permissions),
    )


@v1.post(
    "/chat/stream",
    response_class=EventSourceResponse,
    tags=["chat"],
    dependencies=_chat_limit,
)
async def chat_stream(
    body: ChatRequestDep, principal: PrincipalDep, service: ServiceDep, request_id: RequestIdDep
) -> AsyncIterator[ServerSentEvent]:
    seq = 0
    try:
        async for event in service.stream_turn(
            principal, body.thread_id, body.message, request_id=request_id
        ):
            seq += 1
            yield ServerSentEvent(event=event.type, id=str(seq), data=event)
    except AppError as exc:  # e.g. a second turn won the race after the pre-check
        yield ServerSentEvent(
            event="error",
            id=str(seq + 1),
            data=ErrorEvent(
                request_id=request_id,
                code=exc.code,
                message=exc.user_message,
                retryable=exc.retryable,
            ),
        )


@v1.post("/chat", response_model=FinalEvent, tags=["chat"], dependencies=_chat_limit)
async def chat(
    request: Request,
    body: ChatRequestDep,
    principal: PrincipalDep,
    service: ServiceDep,
    request_id: RequestIdDep,
) -> FinalEvent | JSONResponse:
    async for event in service.stream_turn(
        principal, body.thread_id, body.message, request_id=request_id
    ):
        if isinstance(event, FinalEvent):
            return event
        if isinstance(event, ErrorEvent):
            status = 504 if event.code == "turn_timeout" else 503 if event.retryable else 500
            problem = {
                "type": f"urn:problem:{event.code}",
                "title": event.code.replace("_", " ").capitalize(),
                "status": status,
                "detail": event.message,
                "code": event.code,
                "retryable": event.retryable,
            }
            return problem_response(status, problem, request)
    raise ConflictError("turn ended without a result")  # pragma: no cover


@v1.get(
    "/threads/{thread_id}/messages",
    response_model=ThreadMessages,
    tags=["threads"],
    dependencies=_read_limit,
)
async def thread_messages(
    thread_id: ThreadIdPath, principal: PrincipalDep, service: ServiceDep
) -> ThreadMessages:
    messages = await service.history(principal, thread_id)
    return ThreadMessages(
        thread_id=thread_id, messages=[MessageOut.model_validate(m) for m in messages]
    )


@v1.delete("/threads/{thread_id}", status_code=204, tags=["threads"], dependencies=_read_limit)
async def delete_thread(
    thread_id: ThreadIdPath, principal: PrincipalDep, service: ServiceDep
) -> Response:
    await service.delete_thread(principal, thread_id)
    return Response(status_code=204)
