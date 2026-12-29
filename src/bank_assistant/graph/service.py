"""ChatService: the one entry point for running a conversation turn.

It turns LangGraph's raw stream into a small, typed event protocol that every front end shares
(CLI now, the FastAPI SSE endpoint and Streamlit in Phase 4):

    activity  what the agents are doing (activity panel)
    token     a piece of the draft answer
    approval  the run paused: an action waits for the user's decision (``resume_turn``)
    final     the authoritative answer, citations and diagnostics
    error     a safe, user-facing error (never internal details)

A turn ends with exactly one of ``approval``, ``final`` or ``error``.

``final.message`` is authoritative: the streamed tokens are a draft that later validation (or a
fallback after a failure) may replace (ADR 009).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any, Literal, cast

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.utils.uuid import uuid7
from langgraph.types import Command
from pydantic import BaseModel, Field

from bank_assistant import __version__
from bank_assistant.auth.principal import Permission, Principal
from bank_assistant.config import Settings
from bank_assistant.errors import (
    AppError,
    AuthorizationError,
    ConflictError,
    DependencyError,
    InvalidRequestError,
    NotFoundError,
    RateLimitExceededError,
)
from bank_assistant.feedback.models import AnswerRecord
from bank_assistant.feedback.service import FeedbackService
from bank_assistant.graph.builder import AgentGraph
from bank_assistant.graph.context import AgentContext
from bank_assistant.graph.events import ActivityEvent, ActivityKind
from bank_assistant.graph.prompts import PROMPT_VERSION
from bank_assistant.graph.state import AgentError, AgentState, AnswerInfo, RetrievalLog
from bank_assistant.guardrails.pii import mask_pii
from bank_assistant.guardrails.text import normalize
from bank_assistant.limits.locks import LocalTurnLocks, TurnLocks
from bank_assistant.limits.ratelimit import Decision, MemoryRateLimiter, RateLimiter
from bank_assistant.logging_setup import bind_context, clear_context, get_logger
from bank_assistant.memory.store import UserMemory
from bank_assistant.resilience import deadline
from bank_assistant.resilience.guard import Resilience
from bank_assistant.tools.models import PendingAction, ToolResult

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
    answer_id: str | None = None  # what feedback refers to; also the trace id
    message: str
    intent: str | None = None
    answer: AnswerInfo = Field(default_factory=AnswerInfo)
    retrievals: list[RetrievalLog] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    errors: list[AgentError] = Field(default_factory=list)


class ApprovalEvent(BaseModel):
    type: Literal["approval"] = "approval"
    thread_id: str
    request_id: str
    action: PendingAction
    expires_at: str
    tool_results: list[ToolResult] = Field(default_factory=list)


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    request_id: str
    code: str
    message: str
    retryable: bool = False


ChatEvent = ActivityEvent | TokenEvent | ApprovalEvent | FinalEvent | ErrorEvent
GraphInput = AgentState | Command[Any]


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
    "research_agent": "Research agent",
    "tool_agent": "Tool agent",
    "approval": "Human approval",
    "response_agent": "Response agent",
    "input_guard": "Input guard",
    "refuse": "Refusal",
    "output_guard": "Output guard",
    "summarize_memory": "Summarise memory",
    "recall_memory": "Recall saved notes",
    "save_memory": "Update saved notes",
}
# Nodes of the research subgraph (research/graph.py), shown nested under the research agent.
RESEARCH_LABELS = {
    "plan": "write exploration program",
    "explore": "run exploration program",
    "dispatch": "split into batches",
    "analyze": "analyse batch",
    "delegate": "delegate one level deeper",
    "reduce": "merge findings",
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
        clock: Callable[[], dt.datetime] | None = None,
        resilience: Resilience | None = None,
        memory: UserMemory | None = None,
        feedback: FeedbackService | None = None,
    ) -> None:
        self.memory = memory  # long-term notes; None when switched off
        self.feedback = feedback
        self.graph = graph
        self.settings = settings
        self.health_checks = dict(health_checks or {})
        # One turn at a time per conversation (limits/locks.py); Redis-backed when scaled out.
        self.turn_locks: TurnLocks = turn_locks or LocalTurnLocks()
        self.rate_limiter: RateLimiter = rate_limiter or MemoryRateLimiter()
        self.clock = clock or (lambda: dt.datetime.now(dt.UTC))  # injectable for tests
        self.resilience = resilience or Resilience.disabled()

    # --- request checks (also called by the API *before* it starts streaming) ---------------

    def validate_turn(self, principal: Principal, thread_id: str, message: str) -> str:
        """Return the cleaned message or raise. Cheap and side-effect free."""
        scoped_thread_id(principal, thread_id)
        # Invisible and look-alike characters are removed first, so every later check (and the
        # model) sees what a person reading the message would see (guardrails/text.py).
        text = normalize(message)[0].strip()
        if not text or len(text) > MAX_MESSAGE_CHARS:
            raise InvalidRequestError(f"message must be 1-{MAX_MESSAGE_CHARS} characters")
        if not principal.can(Permission.CHAT):
            raise AuthorizationError(f"role {principal.role} may not chat")
        return text

    async def is_busy(self, principal: Principal, thread_id: str) -> bool:
        return await self.turn_locks.is_held(scoped_thread_id(principal, thread_id))

    async def pending_action(self, principal: Principal, thread_id: str) -> PendingAction | None:
        """The action this conversation is paused on, if any."""
        config: RunnableConfig = {
            "configurable": {"thread_id": scoped_thread_id(principal, thread_id)}
        }
        try:
            snapshot = await self.graph.aget_state(config)
        except Exception as exc:
            raise DependencyError(
                f"could not read conversation state: {type(exc).__name__}",
                user_message="Conversation memory is temporarily unavailable. Please try again.",
            ) from exc
        action = snapshot.values.get("pending_action")
        return action if snapshot.interrupts and isinstance(action, PendingAction) else None

    async def check_not_paused(self, principal: Principal, thread_id: str) -> None:
        if await self.pending_action(principal, thread_id) is not None:
            raise ConflictError(
                f"thread {thread_id} is waiting for an approval",
                user_message="Please approve or reject the pending action first.",
            )

    def _expires_at(self, action: PendingAction) -> dt.datetime:
        requested = dt.datetime.fromisoformat(action.requested_at)
        return requested + dt.timedelta(seconds=self.settings.tools.approval_ttl_s)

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

    def _config(
        self, principal: Principal, thread_id: str, request_id: str, run_id: uuid.UUID
    ) -> RunnableConfig:
        return {
            "run_id": run_id,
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
        try:
            await self.check_not_paused(principal, thread_id)
        except DependencyError as exc:  # memory is down: report it like any failed turn
            yield ErrorEvent(
                request_id=request_id or "",
                code=exc.code,
                message=exc.user_message,
                retryable=exc.retryable,
            )
            return
        log.info("turn_requested", chars=len(text))
        guards = self.settings.guardrails
        if guards.enabled and guards.mask_pii:
            # Before the message is stored, traced or sent to a model provider (PCI DSS).
            text, found = mask_pii(text)
            if found:
                kinds = sorted({f.kind.replace("_", " ") for f in found})
                log.info("input_pii_masked", kinds=kinds, count=len(found))
                yield ActivityEvent(
                    kind=ActivityKind.GUARD,
                    node="input_guard",
                    status="info",
                    message=f"Masked {len(found)} sensitive number(s) in your message "
                    f"({', '.join(kinds)}) before storing it",
                    data={"masked": len(found), "kinds": kinds},
                )
        async for event in self._run(
            principal, thread_id, {"messages": [HumanMessage(text)]}, request_id
        ):
            yield event

    async def resume_turn(
        self,
        principal: Principal,
        thread_id: str,
        *,
        approved: bool,
        comment: str = "",
        request_id: str | None = None,
    ) -> AsyncIterator[ChatEvent]:
        """Continue a paused turn with the user's decision on the pending action.

        The decision is applied to the action stored in the checkpoint, never to anything the
        client sends, so a client cannot approve a different action than the one it was shown.
        An approval that arrives after ``approval_ttl_s`` counts as a rejection.
        """
        scoped_thread_id(principal, thread_id)
        action = await self.pending_action(principal, thread_id)
        if action is None:
            raise ConflictError(
                f"thread {thread_id} has no pending action",
                user_message="There is no action waiting for approval in this conversation.",
            )
        if approved and self.clock() > self._expires_at(action):
            approved, comment = False, "the approval request expired"
        log.info("approval_decided", tool=action.tool, approved=approved)
        resume: Command[Any] = Command(resume={"approved": approved, "comment": comment[:300]})
        async for event in self._run(principal, thread_id, resume, request_id):
            yield event

    async def _run(
        self,
        principal: Principal,
        thread_id: str,
        graph_input: GraphInput,
        request_id: str | None,
    ) -> AsyncIterator[ChatEvent]:
        request_id = request_id or uuid.uuid4().hex[:16]
        scoped = scoped_thread_id(principal, thread_id)
        async with self.turn_locks.hold(scoped):
            run_id = uuid7()  # ours, not the client's request id: trace ids must be unique
            config = self._config(principal, thread_id, request_id, run_id)
            context = AgentContext(principal=principal, request_id=request_id, run_id=str(run_id))
            bind_context(request_id=request_id, user_id=principal.user_id, thread_id=thread_id)
            log.info("turn_started", resume=isinstance(graph_input, Command))
            started: dict[str, float] = {}
            # The hard timeout ends the turn; the budget, a little earlier, lets every node
            # plan around the time left so the answer is not the step that gets cut off.
            hard_s = self.settings.graph.turn_timeout_s
            budget = deadline.start(max(hard_s - 5.0, hard_s * 0.9))
            try:
                async with asyncio.timeout(hard_s):
                    async for item in self.graph.astream(
                        graph_input,
                        config,
                        context=context,
                        stream_mode=["messages", "custom", "tasks"],
                        # The research agent runs a subgraph inside its node; without this
                        # its progress events would not reach this stream (ADR 006).
                        subgraphs=True,
                    ):
                        namespace, mode, payload = cast(tuple[tuple[str, ...], str, Any], item)
                        event = self._translate(namespace, mode, payload, started)
                        if event is not None:
                            yield event
                    snapshot = await self.graph.aget_state(config)
                values = snapshot.values
                action = values.get("pending_action")
                if snapshot.interrupts and isinstance(action, PendingAction):
                    log.info("turn_paused", tool=action.tool, action_id=action.id)
                    yield ApprovalEvent(
                        thread_id=thread_id,
                        request_id=request_id,
                        action=action,
                        expires_at=self._expires_at(action).isoformat(),
                        tool_results=_public(values.get("tool_results", [])),
                    )
                    return
                final = _final_event(values, thread_id, request_id)
                log.info(
                    "turn_completed",
                    intent=final.intent,
                    citations=len(final.answer.citations),
                    tools=[r.tool for r in final.tool_results],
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
                deadline.end(budget)
                clear_context()

    def _translate(
        self, namespace: tuple[str, ...], mode: str, payload: Any, started: dict[str, float]
    ) -> ChatEvent | None:
        if mode == "custom":
            return ActivityEvent.model_validate(payload)
        if mode == "messages":
            chunk, meta = payload
            if (
                not namespace  # only the main graph's answer, never a sub-call's output
                and meta.get("langgraph_node") in STREAMED_NODES
                and isinstance(chunk, AIMessageChunk)
                and chunk.text
            ):
                return TokenEvent(text=chunk.text)
            return None
        if mode == "tasks":
            return _node_event(payload, started, depth=_research_depth(namespace))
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
                out.append({"role": "assistant", "content": m.text, "sources": sources, "id": m.id})
        return out

    async def find_answer(
        self, principal: Principal, thread_id: str, answer_id: str
    ) -> AnswerRecord:
        """The answer a user wants to rate, looked up in *their* conversation.

        Only the id comes from the client: the question, answer and sources are read from the
        checkpoint, so nobody can file feedback about an answer they never got or make one up.
        """
        config: RunnableConfig = {
            "configurable": {"thread_id": scoped_thread_id(principal, thread_id)}
        }
        values = (await self.graph.aget_state(config)).values
        messages = values.get("messages", [])
        for i, m in enumerate(messages):
            if not isinstance(m, AIMessage) or m.id != answer_id:
                continue
            asked = next((q for q in reversed(messages[:i]) if isinstance(q, HumanMessage)), None)
            latest = i == len(messages) - 1  # diagnostics in the state belong to the last turn
            answer = values.get("answer") if latest else None
            sources = m.additional_kwargs.get("sources", [])
            return AnswerRecord(
                answer_id=answer_id,
                question=asked.text if asked else "",
                answer=m.text,
                doc_ids=list(dict.fromkeys(str(s["doc_id"]) for s in sources)),
                intent=values.get("intent") if latest else None,
                degraded=answer.degraded if answer is not None else None,
            )
        raise NotFoundError(
            f"no answer {answer_id} in thread {thread_id}",
            user_message="That answer is no longer part of this conversation.",
        )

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

    def circuits(self) -> dict[str, str]:
        """Every breaker's state (``closed`` / ``open`` / ``half_open``), for health and ops."""
        return {b["name"]: b["state"] for b in self.resilience.breakers.snapshot()}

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


def _research_depth(namespace: tuple[str, ...]) -> int | None:
    """None for the main graph; otherwise how deep in the research recursion the task runs
    (0 = the first research level). Namespaces look like ("research_agent:<id>",
    "delegate:<id>", ...): each ``delegate`` is one level of recursion."""
    if not namespace:
        return None
    return sum(1 for part in namespace if part.split(":", 1)[0] == "delegate")


def _node_event(
    payload: dict[str, Any], started: dict[str, float], depth: int | None = None
) -> ActivityEvent | None:
    """Map LangGraph task start/finish to activity events (the panel's "active node")."""
    name = str(payload.get("name", ""))
    task_id = str(payload.get("id", ""))
    recovering = name.startswith(_HANDLER_PREFIX)
    node = name.removeprefix(_HANDLER_PREFIX)
    label = NODE_LABELS.get(node, node)
    if depth is not None:  # a step inside the research subgraph
        step = RESEARCH_LABELS.get(node, node)
        label = f"Research · {step}" + (f" (depth {depth})" if depth else "")
        node = f"research_agent/{node}"
    if "triggers" in payload:  # task started
        started[task_id] = time.perf_counter()
        message = f"Recovering from a {label} failure" if recovering else f"{label} started"
        return ActivityEvent(
            kind=ActivityKind.NODE,
            node=node,
            status="started",
            message=message,
            data={"label": label, "task_id": task_id},
        )
    t0 = started.pop(task_id, None)
    ms = round((time.perf_counter() - t0) * 1000, 1) if t0 is not None else None
    if payload.get("error"):
        return ActivityEvent(
            kind=ActivityKind.NODE,
            node=node,
            status="failed",
            message=f"{label} failed",
            data={"duration_ms": ms, "task_id": task_id},
        )
    return ActivityEvent(
        kind=ActivityKind.NODE,
        node=node,
        status="completed",
        message=f"{label} finished",
        data={"duration_ms": ms, "recovery": recovering, "task_id": task_id},
    )


def _final_event(values: dict[str, Any], thread_id: str, request_id: str) -> FinalEvent:
    last = next((m for m in reversed(values.get("messages", [])) if isinstance(m, AIMessage)), None)
    return FinalEvent(
        thread_id=thread_id,
        request_id=request_id,
        answer_id=last.id if last else None,
        message=last.text if last else "",
        intent=values.get("intent"),
        answer=values.get("answer") or AnswerInfo(),
        retrievals=values.get("retrievals", []),
        tool_results=_public(values.get("tool_results", [])),
        errors=values.get("errors", []),
    )


def _public(results: list[ToolResult]) -> list[ToolResult]:
    """Tool results for clients: without the raw structured data (it can be large, and the
    UI shows the LLM-facing text)."""
    return [r.model_copy(update={"data": None}) for r in results]
