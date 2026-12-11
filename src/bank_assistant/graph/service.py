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

import re
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal, cast

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from bank_assistant import __version__
from bank_assistant.auth.principal import Permission, Principal
from bank_assistant.config import Settings
from bank_assistant.errors import AppError, AuthorizationError, InvalidRequestError
from bank_assistant.graph.builder import AgentGraph
from bank_assistant.graph.context import AgentContext
from bank_assistant.graph.events import ActivityEvent
from bank_assistant.graph.prompts import PROMPT_VERSION
from bank_assistant.graph.state import AgentError, AnswerInfo, RetrievalLog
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


class ChatService:
    def __init__(self, graph: AgentGraph, settings: Settings) -> None:
        self.graph = graph
        self.settings = settings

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

    async def stream_turn(
        self, principal: Principal, thread_id: str, message: str
    ) -> AsyncIterator[ChatEvent]:
        request_id = uuid.uuid4().hex[:16]
        text = message.strip()
        if not text or len(text) > MAX_MESSAGE_CHARS:
            raise InvalidRequestError(f"message must be 1-{MAX_MESSAGE_CHARS} characters")
        if not principal.can(Permission.CHAT):
            raise AuthorizationError(f"role {principal.role} may not chat")
        config = self._config(principal, thread_id, request_id)
        context = AgentContext(principal=principal, request_id=request_id)
        bind_context(request_id=request_id, user_id=principal.user_id, thread_id=thread_id)
        log.info("turn_started", chars=len(text))
        try:
            async for item in self.graph.astream(
                {"messages": [HumanMessage(text)]},
                config,
                context=context,
                stream_mode=["messages", "custom"],
            ):
                mode, payload = cast(tuple[str, Any], item)
                if mode == "custom":
                    yield ActivityEvent.model_validate(payload)
                elif mode == "messages":
                    chunk, meta = payload
                    if (
                        meta.get("langgraph_node") in STREAMED_NODES
                        and isinstance(chunk, AIMessageChunk)
                        and chunk.text
                    ):
                        yield TokenEvent(text=chunk.text)
            values = (await self.graph.aget_state(config)).values
            final = _final_event(values, thread_id, request_id)
            log.info(
                "turn_completed",
                intent=final.intent,
                citations=len(final.answer.citations),
                errors=[e.code for e in final.errors],
            )
            yield final
        except AppError as exc:
            log.warning("turn_failed", code=exc.code, error=exc.detail)
            yield ErrorEvent(
                request_id=request_id,
                code=exc.code,
                message=exc.user_message,
                retryable=exc.retryable,
            )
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
