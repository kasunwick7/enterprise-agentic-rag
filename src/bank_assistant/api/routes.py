"""HTTP routes.

    GET    /health/live                     process is up (no auth; for the orchestrator)
    GET    /health/ready                    dependencies reachable (no auth; 503 if not)
    GET    /v1/me                           who am I, what may I do
    POST   /v1/chat/stream                  one turn, streamed as Server-Sent Events
    POST   /v1/chat                         one turn, single JSON response
    POST   /v1/threads/{thread_id}/approval approve or reject the pending action (SSE)
    GET    /v1/threads/{thread_id}/messages conversation history and any pending action
    DELETE /v1/threads/{thread_id}          forget a conversation
    POST   /v1/feedback                     rate an answer (thumbs up/down, reasons, comment)
    GET    /v1/memories                     what the assistant remembers about the caller
    DELETE /v1/memories/{memory_id}         forget one note
    DELETE /v1/memories                     forget everything about the caller
    GET    /v1/ops/feedback                 ratings overview for reviewers (operate permission)
    GET    /v1/ops/resilience               breakers and active faults (operate permission)
    PUT    /v1/ops/faults                   set injected faults (dev/test only)
    DELETE /v1/ops/faults                   clear injected faults
    POST   /v1/ops/breakers/reset           close every breaker

SSE stream: ``event: activity | token | approval | final | error``, ``data:`` the event as
JSON, ``id:`` a sequence number. ``final`` is authoritative; tokens are a draft (ADR 009).
The server sends keep-alive comments every 15 s so proxies do not close an idle stream. If
the client disconnects, the turn is cancelled.

Human in the loop: a turn that wants to change data ends with ``approval`` instead of
``final``. The conversation is then paused: new messages get 409 until the user answers via
``/approval``, whose stream continues the same turn and ends with ``final``.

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
    ApprovalRequestDep,
    ChatRequestDep,
    PrincipalDep,
    RateLimit,
    RequestIdDep,
    ServiceDep,
    require,
)
from bank_assistant.api.errors import problem_response
from bank_assistant.api.schemas import (
    THREAD_ID_PATTERN,
    BreakerOut,
    FaultsRequest,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    MemoryList,
    MeResponse,
    MessageOut,
    ResilienceStatus,
    ThreadMessages,
)
from bank_assistant.auth.principal import Permission, Principal
from bank_assistant.errors import (
    AppError,
    AuthorizationError,
    ConflictError,
    InvalidRequestError,
    MemoryStoreError,
    NotFoundError,
)
from bank_assistant.feedback.models import FeedbackSummary
from bank_assistant.feedback.service import FeedbackService
from bank_assistant.graph.service import (
    ApprovalEvent,
    ChatEvent,
    ChatService,
    ErrorEvent,
    FinalEvent,
)
from bank_assistant.logging_setup import get_logger
from bank_assistant.memory.store import UserMemory
from bank_assistant.resilience.faults import CATALOG as FAULT_CATALOG

log = get_logger(__name__)

ThreadIdPath = Annotated[str, Path(pattern=THREAD_ID_PATTERN)]

health = APIRouter(tags=["health"])
# Without these no turn can complete: conversation state is read and written every turn.
CRITICAL_CHECKS = ("checkpointer",)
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
    circuits = {k: v for k, v in service.circuits().items() if v != "closed"}
    # Not ready (503) only when no turn can work at all. A search index, the MCP server or the
    # identity provider being down degrades answers but does not stop them, and every replica
    # sees the same outage: failing readiness for it would take the whole service offline,
    # turning one dependency's failure into a total one (ADR 010).
    down = [k for k in CRITICAL_CHECKS if checks.get(k, "ok") != "ok"]
    healthy = all(v == "ok" for v in checks.values()) and not circuits
    status = "down" if down else "ok" if healthy else "degraded"
    body = HealthResponse(status=status, version=__version__, checks=checks, circuits=circuits)
    return JSONResponse(body.model_dump(), status_code=503 if down else 200)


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
    events = service.stream_turn(principal, body.thread_id, body.message, request_id=request_id)
    async for sse in _sse(events, request_id):
        yield sse


@v1.post(
    "/threads/{thread_id}/approval",
    response_class=EventSourceResponse,
    tags=["chat"],
    dependencies=_chat_limit,
)
async def approval_stream(
    thread_id: ThreadIdPath,
    body: ApprovalRequestDep,
    principal: PrincipalDep,
    service: ServiceDep,
    request_id: RequestIdDep,
) -> AsyncIterator[ServerSentEvent]:
    events = service.resume_turn(
        principal, thread_id, approved=body.approved, comment=body.comment, request_id=request_id
    )
    async for sse in _sse(events, request_id):
        yield sse


async def _sse(events: AsyncIterator[ChatEvent], request_id: str) -> AsyncIterator[ServerSentEvent]:
    seq = 0
    try:
        async for event in events:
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
        if isinstance(event, ApprovalEvent):  # the JSON endpoint has no way to pause
            return JSONResponse(event.model_dump(mode="json"), status_code=202)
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
        thread_id=thread_id,
        messages=[MessageOut.model_validate(m) for m in messages],
        pending_action=await service.pending_action(principal, thread_id),
    )


@v1.delete("/threads/{thread_id}", status_code=204, tags=["threads"], dependencies=_read_limit)
async def delete_thread(
    thread_id: ThreadIdPath, principal: PrincipalDep, service: ServiceDep
) -> Response:
    await service.delete_thread(principal, thread_id)
    return Response(status_code=204)


# --- feedback and long-term memory (ADR 007, 013) ----------------------------------------------


def _feedback(service: ChatService) -> FeedbackService:
    if service.feedback is None:
        raise MemoryStoreError("feedback is not configured")
    return service.feedback


@v1.post("/feedback", response_model=FeedbackResponse, tags=["feedback"], dependencies=_read_limit)
async def rate_answer(
    body: FeedbackRequest, principal: PrincipalDep, service: ServiceDep
) -> FeedbackResponse:
    answer = await service.find_answer(principal, body.thread_id, body.answer_id)
    record = await _feedback(service).rate(
        principal, answer, body.rating, body.reasons, body.comment
    )
    return FeedbackResponse(
        answer_id=record.answer_id, rating=record.rating, reasons=record.reasons
    )


def _memory(service: ChatService) -> UserMemory:
    if service.memory is None:
        raise NotFoundError("long-term memory is off", user_message="Saved notes are turned off.")
    return service.memory


# The user id always comes from the token: there is no way to ask for someone else's notes.
@v1.get("/memories", response_model=MemoryList, tags=["memory"], dependencies=_read_limit)
async def list_memories(principal: PrincipalDep, service: ServiceDep) -> MemoryList:
    if service.memory is None:
        return MemoryList(enabled=False, memories=[])
    return MemoryList(enabled=True, memories=await service.memory.notes(principal.user_id))


@v1.delete("/memories/{memory_id}", status_code=204, tags=["memory"], dependencies=_read_limit)
async def delete_memory(
    memory_id: ThreadIdPath, principal: PrincipalDep, service: ServiceDep
) -> Response:
    if not await _memory(service).delete(principal.user_id, memory_id):
        raise NotFoundError(f"no memory {memory_id}")
    return Response(status_code=204)


@v1.delete("/memories", status_code=204, tags=["memory"], dependencies=_read_limit)
async def forget_me(principal: PrincipalDep, service: ServiceDep) -> Response:
    deleted = await _memory(service).clear(principal.user_id)
    log.info("memories_cleared", user_id=principal.user_id, count=deleted)
    return Response(status_code=204)


# --- operations (ADR 010) -----------------------------------------------------------------------

OperatorDep = Annotated[Principal, Depends(require(Permission.OPERATE))]


@v1.get(
    "/ops/feedback",
    response_model=FeedbackSummary,
    tags=["operations"],
    dependencies=_read_limit,
)
async def feedback_summary(principal: OperatorDep, service: ServiceDep) -> FeedbackSummary:
    return await _feedback(service).summary()


def _resilience_status(service: ChatService) -> ResilienceStatus:
    r = service.resilience
    return ResilienceStatus(
        breakers=[BreakerOut.model_validate(b) for b in r.breakers.snapshot()],
        faults=r.faults.spec,
        fault_hits=dict(r.faults.hits),
        fault_injection_allowed=r.faults.enabled,
        catalog=FAULT_CATALOG if r.faults.enabled else {},
    )


@v1.get(
    "/ops/resilience",
    response_model=ResilienceStatus,
    tags=["operations"],
    dependencies=_read_limit,
)
async def resilience_status(principal: OperatorDep, service: ServiceDep) -> ResilienceStatus:
    return _resilience_status(service)


@v1.put(
    "/ops/faults", response_model=ResilienceStatus, tags=["operations"], dependencies=_read_limit
)
async def set_faults(
    body: FaultsRequest, principal: OperatorDep, service: ServiceDep
) -> ResilienceStatus:
    faults = service.resilience.faults
    if not faults.enabled:
        raise AuthorizationError("fault injection is disabled in production")
    try:
        faults.set(body.faults)
    except ValueError as exc:
        raise InvalidRequestError(str(exc), user_message=str(exc)) from exc
    log.warning("faults_changed_by", user_id=principal.user_id, faults=faults.spec)
    return _resilience_status(service)


@v1.delete(
    "/ops/faults", response_model=ResilienceStatus, tags=["operations"], dependencies=_read_limit
)
async def clear_faults(principal: OperatorDep, service: ServiceDep) -> ResilienceStatus:
    service.resilience.faults.clear()
    return _resilience_status(service)


@v1.post(
    "/ops/breakers/reset",
    response_model=ResilienceStatus,
    tags=["operations"],
    dependencies=_read_limit,
)
async def reset_breakers(principal: OperatorDep, service: ServiceDep) -> ResilienceStatus:
    service.resilience.breakers.reset()
    log.warning("breakers_reset_by", user_id=principal.user_id)
    return _resilience_status(service)
