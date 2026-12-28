"""Activity events: the live "what is the agent doing" feed behind the UI's activity panel.

Nodes call ``emit(...)``; LangGraph delivers the event on the ``custom`` stream to whoever is
streaming the run (CLI now, SSE endpoint in Phase 4). Events are small, JSON-safe and never
contain document text or secrets.
"""

from __future__ import annotations

import datetime as dt
from enum import StrEnum
from typing import Any, Literal

from langgraph.config import get_stream_writer
from pydantic import BaseModel, Field

from bank_assistant.logging_setup import get_logger

log = get_logger(__name__)


class ActivityKind(StrEnum):
    NODE = "node"  # a graph node started / finished
    ROUTING = "routing"  # supervisor decisions
    RETRIEVAL = "retrieval"
    TOOL = "tool"
    RESEARCH = "research"  # the research agent's plan, exploration, batches and report
    GUARD = "guard"  # guardrail decisions: input checks, quarantined content, output checks
    RESILIENCE = "resilience"  # breakers opening/closing, injected faults, time-budget decisions
    MEMORY = "memory"
    VALIDATION = "validation"
    RESPONSE = "response"
    ERROR = "error"


Status = Literal["started", "completed", "failed", "info"]


class ActivityEvent(BaseModel):
    type: Literal["activity"] = "activity"
    kind: ActivityKind
    node: str
    status: Status = "info"
    message: str
    data: dict[str, Any] = Field(default_factory=dict)
    at: str = Field(default_factory=lambda: dt.datetime.now(dt.UTC).isoformat())


def emit(kind: ActivityKind, node: str, message: str, status: Status = "info", **data: Any) -> None:
    event = ActivityEvent(kind=kind, node=node, status=status, message=message, data=data)
    log.debug("activity", **event.model_dump(exclude={"type", "at"}))
    try:
        writer = get_stream_writer()
    except RuntimeError:  # called outside a graph run (unit tests of helpers)
        return
    writer(event.model_dump())
