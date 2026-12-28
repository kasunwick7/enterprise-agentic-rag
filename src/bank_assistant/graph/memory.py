"""Conversation memory: per-turn reset, rolling summarisation, and the checkpointer (ADR 007).

**Short-term memory** is the checkpointer. After every node LangGraph saves the whole state
under the run's ``thread_id``; the next turn on that thread starts from it. That is how the
assistant remembers earlier questions, and also what lets a run pause for human approval and
resume later (Phase 6).

**Context-window management.** Messages grow every turn. Once they exceed a token budget,
``summarize_memory`` folds the older ones into ``summary`` (cheap ``worker`` slot) and deletes
them from ``messages`` with ``RemoveMessage``. Recent turns stay verbatim.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import aiosqlite
from langchain_core.messages import AnyMessage, HumanMessage, RemoveMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Overwrite

from bank_assistant.aio import ensure_selector_loop
from bank_assistant.config import MemorySettings
from bank_assistant.errors import ConfigurationError
from bank_assistant.graph.events import ActivityKind, emit
from bank_assistant.graph.prompts import SUMMARY_SYSTEM, render_transcript
from bank_assistant.graph.state import STATE_TYPES, AgentState
from bank_assistant.knowledge.chunker import estimate_tokens
from bank_assistant.knowledge.models import AccessLevel, Department, DocumentType
from bank_assistant.llm import ModelHandle
from bank_assistant.logging_setup import get_logger

log = get_logger(__name__)


def begin_turn(state: AgentState) -> dict[str, Any]:
    """Reset per-turn keys; ``Overwrite`` bypasses the append/merge reducers."""
    history = len(state.get("messages", [])) - 1
    emit(
        ActivityKind.MEMORY,
        "begin_turn",
        f"Conversation loaded: {history} earlier messages"
        + (" plus a summary of older turns" if state.get("summary") else ""),
        earlier_messages=history,
        has_summary=bool(state.get("summary")),
    )
    return {
        "turn": state.get("turn", 0) + 1,
        "intent": None,
        "plan": [],
        "active_step": None,
        "step_count": 0,
        "replans": 0,
        "evidence": Overwrite([]),
        "retrievals": Overwrite([]),
        "tool_results": Overwrite([]),
        "research": None,
        "input_check": None,
        "quarantined": Overwrite([]),
        "regenerations": 0,
        "guard_feedback": None,
        "pending_action": None,
        "errors": Overwrite([]),
        "answer": None,
    }


def conversation_tokens(state: AgentState) -> int:
    return estimate_tokens(state.get("summary", "")) + sum(
        estimate_tokens(m.text) for m in state.get("messages", [])
    )


class Summarizer:
    def __init__(self, worker: ModelHandle, settings: MemorySettings) -> None:
        self._llm = worker.chat()
        self.settings = settings

    def needed(self, state: AgentState) -> bool:
        return (
            len(state.get("messages", [])) > self.settings.keep_recent_messages
            and conversation_tokens(state) > self.settings.summarize_after_tokens
        )

    def split(self, messages: list[AnyMessage]) -> tuple[list[AnyMessage], list[AnyMessage]]:
        """(to summarise, to keep). The kept part starts at a user message, so a question is
        never separated from its answer."""
        cut = max(len(messages) - self.settings.keep_recent_messages, 0)
        while cut > 0 and not isinstance(messages[cut], HumanMessage):
            cut -= 1
        return messages[:cut], messages[cut:]

    async def __call__(self, state: AgentState) -> dict[str, Any]:
        old, recent = self.split(state.get("messages", []))
        if not old:
            return {}
        emit(ActivityKind.MEMORY, "summarize_memory", "Summarising older turns", "started")
        reply = await self._llm.ainvoke(
            [
                SystemMessage(SUMMARY_SYSTEM),
                HumanMessage(
                    f"Previous summary:\n{state.get('summary') or '(none)'}\n\n"
                    f"New messages:\n{render_transcript(old)}"
                ),
            ]
        )
        summary = reply.text.strip()
        emit(
            ActivityKind.MEMORY,
            "summarize_memory",
            f"Folded {len(old)} messages into the summary; {len(recent)} kept verbatim",
            "completed",
            summarized=len(old),
            kept=len(recent),
        )
        removals = [RemoveMessage(id=m.id) for m in old if m.id]
        return {"summary": summary, "messages": removals}


# --- checkpointer --------------------------------------------------------------------------------


def checkpoint_serializer() -> JsonPlusSerializer:
    """Deserialise only known types from checkpoints.

    A checkpoint is revived into Python objects. If the store were tampered with, an
    unrestricted deserialiser could be made to construct arbitrary classes. We allow the
    library's safe built-ins plus exactly our state types.
    """
    allowed: list[type] = [*STATE_TYPES, AccessLevel, Department, DocumentType]
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)


@asynccontextmanager
async def open_checkpointer(settings: MemorySettings) -> AsyncIterator[BaseCheckpointSaver[Any]]:
    serde = checkpoint_serializer()
    if settings.checkpointer == "memory":
        yield InMemorySaver(serde=serde)
    elif settings.checkpointer == "sqlite":
        settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(settings.sqlite_path) as conn:
            saver = AsyncSqliteSaver(conn, serde=serde)
            await saver.setup()
            log.info("checkpointer_ready", backend="sqlite", path=str(settings.sqlite_path))
            yield saver
    else:
        async with _postgres_saver(settings, serde) as pg_saver:
            yield pg_saver


@asynccontextmanager
async def _postgres_saver(
    settings: MemorySettings, serde: JsonPlusSerializer
) -> AsyncIterator[BaseCheckpointSaver[Any]]:
    """Checkpoints in Postgres, shared by every API replica (ADR 007).

    A connection pool rather than one connection: concurrent turns each borrow a connection.
    ``autocommit`` and ``dict_row`` are what the saver expects; ``prepare_threshold=0`` turns
    off server-side prepared statements, which break behind PgBouncer-style poolers.
    """
    if settings.postgres_url is None:
        raise ConfigurationError("MEMORY__POSTGRES_URL is not set")
    ensure_selector_loop("the Postgres checkpointer")
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        settings.postgres_url.get_secret_value(),
        min_size=1,
        max_size=settings.postgres_pool_size,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    try:
        await pool.open(wait=True, timeout=10)
    except Exception as exc:
        raise ConfigurationError(f"cannot connect to Postgres: {exc}") from exc
    try:
        saver = AsyncPostgresSaver(pool, serde=serde)
        await saver.setup()  # creates/migrates the checkpoint tables
        log.info("checkpointer_ready", backend="postgres", pool_size=settings.postgres_pool_size)
        yield saver
    finally:
        await pool.close()
