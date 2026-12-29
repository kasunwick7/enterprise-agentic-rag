"""Request and response bodies of the public API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from bank_assistant.feedback.models import MAX_COMMENT_CHARS, Rating, Reason
from bank_assistant.graph.service import MAX_MESSAGE_CHARS
from bank_assistant.memory.models import Memory
from bank_assistant.tools.models import PendingAction

THREAD_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    thread_id: str = Field(pattern=THREAD_ID_PATTERN, examples=["c-4f2a9b"])


class ApprovalRequest(BaseModel):
    """The user's decision on the action a conversation is paused on. It carries no action
    details: the server applies it to the action stored in the checkpoint."""

    model_config = ConfigDict(extra="forbid")

    approved: bool
    comment: str = Field(default="", max_length=300)


class MeResponse(BaseModel):
    user_id: str
    username: str
    display_name: str
    role: str
    department: str | None
    clearance: str
    permissions: list[str]


class MessageOut(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    id: str | None = None  # assistant messages: the answer id that feedback refers to


class ThreadMessages(BaseModel):
    thread_id: str
    messages: list[MessageOut]
    pending_action: PendingAction | None = None  # set when the conversation waits for approval


class FeedbackRequest(BaseModel):
    """A rating. The answer itself is read from the conversation, not from the client."""

    model_config = ConfigDict(extra="forbid")

    thread_id: str = Field(pattern=THREAD_ID_PATTERN)
    answer_id: str = Field(pattern=r"^[0-9a-f-]{36}$")
    rating: Rating
    reasons: list[Reason] = Field(default_factory=list, max_length=6)
    comment: str = Field(default="", max_length=MAX_COMMENT_CHARS)


class FeedbackResponse(BaseModel):
    answer_id: str
    rating: Rating
    reasons: list[Reason]


class MemoryList(BaseModel):
    enabled: bool
    memories: list[Memory]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "down", "starting"]
    version: str
    checks: dict[str, str] = Field(default_factory=dict)
    circuits: dict[str, str] = Field(default_factory=dict)  # breakers not closed


class BreakerOut(BaseModel):
    name: str
    label: str
    state: Literal["closed", "open", "half_open"]
    consecutive_failures: int
    total_failures: int
    rejected: int
    retry_in_s: float
    last_error: str | None = None


class ResilienceStatus(BaseModel):
    """Circuit breakers and fault injection (ADR 010), for operators."""

    breakers: list[BreakerOut]
    faults: str  # active faults, e.g. "retrieval.dense,mcp:timeout"
    fault_hits: dict[str, int]
    fault_injection_allowed: bool  # false in production
    catalog: dict[str, str]  # drills a person can pick, with what each demonstrates


class FaultsRequest(BaseModel):
    faults: str = Field(max_length=500, examples=["retrieval.dense,mcp:timeout"])
