"""Request and response bodies of the public API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from bank_assistant.graph.service import MAX_MESSAGE_CHARS

THREAD_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    thread_id: str = Field(pattern=THREAD_ID_PATTERN, examples=["c-4f2a9b"])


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


class ThreadMessages(BaseModel):
    thread_id: str
    messages: list[MessageOut]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "starting"]
    version: str
    checks: dict[str, str] = Field(default_factory=dict)
