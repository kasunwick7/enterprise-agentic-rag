"""ChatService: the one entry point for running a conversation turn.

It turns LangGraph's raw stream into a small, typed event protocol that every front end shares
(CLI now, the FastAPI SSE endpoint and Streamlit in Phase 4):

    activity  what the agents are doing (activity panel)
    token     a piece of the draft answer
    final     the authoritative answer, citations and diagnostics
    error     a safe, user-facing error (never internal details)

``final.message`` is authoritative: the streamed tokens are a draft that later validation (or a
fallback after a failure) may replace (ADR 009).
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any, Literal, cast

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from bank_assistant import __version__
from bank_assistant.auth.principal import Permission, Principal
from bank_assistant.config import Settings
from bank_assistant.errors import (
    AppError,
    AuthorizationError,
    ConflictError,
    InvalidRequestError,
    RateLimitExceededError,
)
from bank_assistant.graph.builder import AgentGraph
from bank_assistant.graph.context import AgentContext
from bank_assistant.graph.events import ActivityEvent, ActivityKind
from bank_assistant.graph.prompts import PROMPT_VERSION
from bank_assistant.graph.state import AgentError, AnswerInfo, RetrievalLog
from bank_assistant.limits.locks import LocalTurnLocks, TurnLocks
from bank_assistant.limits.ratelimit import Decision, MemoryRateLimiter, RateLimiter
from bank_assistant.logging_setup import bind_context, clear_context, get_logger

log = get_logger(__name__)

MAX_MESSAGE_CHARS = 4000
_THREAD_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
STREAMED_NODES = frozenset({"response_agent"})  # only the answer is streamed as tokens


class TokenEvent(BaseModel):
    type: Literal["token"] = "token"
    text: str


class FinalEvent(BaseModel):
    type: Literal["final"] = "final"
    thread_id: str
    request_id: str
    message: str
    intent: str | None = None
    answer: AnswerInfo = Field(default_factory=AnswerInfo)
    retrievals: list[RetrievalLog] = Field(default_factory=list)
    errors: list[AgentError] = Field(default_factory=list)


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    request_id: str
    code: str
    message: str
    retryable: bool = False


ChatEvent = ActivityEvent | TokenEvent | FinalEvent | ErrorEvent


def scoped_thread_id(principal: Principal, thread_id: str) -> str:
    """Checkpoints are keyed by user *and* thread: a user who guesses another user's thread id
    still only ever reads their own conversations."""
    if not _THREAD_ID.match(thread_id):
        raise InvalidRequestError("thread id must be 1-64 letters, digits, '-' or '_'")
    return f"{principal.user_id}::{thread_id}"


HealthCheck = Callable[[], Awaitable[object]]

NODE_LABELS = {
    "begin_turn": "Load conversation memory",
    "supervisor": "Supervisor",
    "retrieval_agent": "Retrieval agent",
    "response_agent": "Response agent",
    "summarize_memory": "Summarise memory",
}
_HANDLER_PREFIX = "__error_handler__"


class ChatService:
    def __init__(
        self,
        graph: AgentGraph,
        settings: Settings,
        health_checks: Mapping[str, HealthCheck] | None = None,
        *,
        turn_locks: TurnLocks | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self.graph = graph
        self.settings = settings
        self.health_checks = dict(health_checks or {})
        # One turn at a time per conversation (limits/locks.py); Redis-backed when scaled out.
        self.turn_locks: TurnLocks = turn_locks or LocalTurnLocks()
        self.rate_limiter: RateLimiter = rate_limiter or MemoryRateLimiter()

    # --- request checks (also called by the API *before* it starts streaming) ---------------

    def validate_turn(self, principal: Principal, thread_id: str, message: str) -> str:
        """Return the cleaned message or raise. Cheap and side-effect free."""
        scoped_thread_id(principal, thread_id)
        text = message.strip()
        if not text or len(text) > MAX_MESSAGE_CHARS:
            raise InvalidRequestError(f"message must be 1-{MAX_MESSAGE_CHARS} characters")
        if not principal.can(Permission.CHAT):
            raise AuthorizationError(f"role {principal.role} may not chat")
        return text

    async def is_busy(self, principal: Principal, thread_id: str) -> bool:
        return await self.turn_locks.is_held(scoped_thread_id(principal, thread_id))

    async def check_rate(self, principal: Principal, cost: float) -> Decision | None:
        """Spend ``cost`` from the caller's token bucket, or raise RateLimitExceededError.
        Returns None when rate limiting is switched off."""
        limits = self.settings.rate_limit
        if not limits.enabled:
            return None
        bucket = limits.buckets[principal.role.value]
        decision = await self.rate_limiter.acquire(f"user:{principal.user_id}", bucket, cost)
        if not decision.allowed:
            log.info(
                "rate_limited", user_id=principal.user_id, retry_after_s=decision.retry_after_s
            )
            raise RateLimitExceededError(decision.retry_after_s, f"user {principal.user_id}")
        return decision

    def _config(self, principal: Principal, thread_id: str, request_id: str) -> RunnableConfig:
        return {
            "configurable": {"thread_id": scoped_thread_id(principal, thread_id)},
            "recursion_limit": self.settings.graph.recursion_limit,
            "run_name": "chat_turn",
            "tags": ["chat", f"role:{principal.role.value}"],
            "metadata": {
                "user_id": principal.user_id,
                "role": principal.role.value,
                "thread_id": thread_id,
                "request_id": request_id,
                "prompt_version": PROMPT_VERSION,
                "app_version": __version__,
            },
        }

    # --- the turn ---------------------------------------------------------------------------

    async def stream_turn(
        self,
        principal: Principal,
        thread_id: str,
        message: str,
        *,
        request_id: str | None = None,
    ) -> AsyncIterator[ChatEvent]:
        text = self.validate_turn(principal, thread_id, message)
        request_id = request_id or uuid.uuid4().hex[:16]
        scoped = scoped_thread_id(principal, thread_id)
        async with self.turn_locks.hold(scoped):
            config = self._config(principal, thread_id, request_id)
            context = AgentContext(principal=principal, request_id=request_id)
            bind_context(request_id=request_id, user_id=principal.user_id, thread_id=thread_id)
            log.info("turn_started", chars=len(text))
            started: dict[str, float] = {}
            try:
                async with asyncio.timeout(self.settings.graph.turn_timeout_s):
                    async for item in self.graph.astream(
                        {"messages": [HumanMessage(text)]},
                        config,
                        context=context,
                        stream_mode=["messages", "custom", "tasks"],
                    ):
                        mode, payload = cast(tuple[str, Any], item)
                        event = self._translate(mode, payload, started)
                        if event is not None:
                            yield event
                    values = (await self.graph.aget_state(config)).values
                final = _final_event(values, thread_id, request_id)
                log.info(
                    "turn_completed",
                    intent=final.intent,
                    citations=len(final.answer.citations),
                    errors=[e.code for e in final.errors],
                )
                yield final
            except TimeoutError:
                log.warning("turn_timeout", timeout_s=self.settings.graph.turn_timeout_s)
                yield ErrorEvent(
                    request_id=request_id,
                    code="turn_timeout",
                    message="This is taking longer than expected. Please try again.",
                    retryable=True,
                )
            except AppError as exc:
                log.warning("turn_failed", code=exc.code, error=exc.detail)
                yield ErrorEvent(
                    request_id=request_id,
                    code=exc.code,
                    message=exc.user_message,
                    retryable=exc.retryable,
                )
            except asyncio.CancelledError:
                log.info("turn_cancelled")  # client went away; the graph run is cancelled too
                raise
            except Exception:
                log.exception("turn_crashed")
                yield ErrorEvent(
                    request_id=request_id,
                    code="internal_error",
                    message="Something went wrong while answering. Please try again.",
                    retryable=True,
                )
            finally:
                clear_context()

    def _translate(self, mode: str, payload: Any, started: dict[str, float]) -> ChatEvent | None:
        if mode == "custom":
            return ActivityEvent.model_validate(payload)
        if mode == "messages":
            chunk, meta = payload
            if (
                meta.get("langgraph_node") in STREAMED_NODES
                and isinstance(chunk, AIMessageChunk)
                and chunk.text
            ):
                return TokenEvent(text=chunk.text)
            return None
        if mode == "tasks":
            return _node_event(payload, started)
        return None

    # --- conversations ----------------------------------------------------------------------

    async def history(self, principal: Principal, thread_id: str) -> list[dict[str, Any]]:
        """The visible conversation (older turns may have been folded into the summary)."""
        config: RunnableConfig = {
            "configurable": {"thread_id": scoped_thread_id(principal, thread_id)}
        }
        values = (await self.graph.aget_state(config)).values
        out: list[dict[str, Any]] = []
        for m in values.get("messages", []):
            if isinstance(m, HumanMessage):
                out.append({"role": "user", "content": m.text})
            elif isinstance(m, AIMessage):
                sources = m.additional_kwargs.get("sources", [])
                out.append({"role": "assistant", "content": m.text, "sources": sources})
        return out

    async def delete_thread(self, principal: Principal, thread_id: str) -> None:
        """Forget a conversation: every checkpoint of this user's thread is deleted."""
        scoped = scoped_thread_id(principal, thread_id)
        if await self.is_busy(principal, thread_id):
            raise ConflictError(f"thread {thread_id} has a turn in progress")
        checkpointer = self.graph.checkpointer
        if checkpointer is None or isinstance(checkpointer, bool):
            return
        await checkpointer.adelete_thread(scoped)
        log.info("thread_deleted", thread_id=thread_id, user_id=principal.user_id)

    async def health(self, timeout_s: float = 3.0) -> dict[str, str]:
        async def run(check: HealthCheck) -> str:
            try:
                async with asyncio.timeout(timeout_s):
                    await check()
            except Exception as exc:
                return f"error: {type(exc).__name__}"
            return "ok"

        names = list(self.health_checks)
        results = await asyncio.gather(*(run(self.health_checks[n]) for n in names))
        return dict(zip(names, results, strict=True))


def _node_event(payload: dict[str, Any], started: dict[str, float]) -> ActivityEvent | None:
    """Map LangGraph task start/finish to activity events (the panel's "active node")."""
    name = str(payload.get("name", ""))
    task_id = str(payload.get("id", ""))
    recovering = name.startswith(_HANDLER_PREFIX)
    node = name.removeprefix(_HANDLER_PREFIX)
    label = NODE_LABELS.get(node, node)
    if "triggers" in payload:  # task started
        started[task_id] = time.perf_counter()
        message = f"Recovering from a {label} failure" if recovering else f"{label} started"
        return ActivityEvent(kind=ActivityKind.NODE, node=node, status="started", message=message)
    t0 = started.pop(task_id, None)
    ms = round((time.perf_counter() - t0) * 1000, 1) if t0 is not None else None
    if payload.get("error"):
        return ActivityEvent(
            kind=ActivityKind.NODE,
            node=node,
            status="failed",
            message=f"{label} failed",
            data={"duration_ms": ms},
        )
    return ActivityEvent(
        kind=ActivityKind.NODE,
        node=node,
        status="completed",
        message=f"{label} finished",
        data={"duration_ms": ms, "recovery": recovering},
    )


def _final_event(values: dict[str, Any], thread_id: str, request_id: str) -> FinalEvent:
    last = next((m for m in reversed(values.get("messages", [])) if isinstance(m, AIMessage)), None)
    return FinalEvent(
        thread_id=thread_id,
        request_id=request_id,
        message=last.text if last else "",
        intent=values.get("intent"),
        answer=values.get("answer") or AnswerInfo(),
        retrievals=values.get("retrievals", []),
        errors=values.get("errors", []),
    )
