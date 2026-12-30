"""Tool data: what a tool is (``ToolSpec``), what one call produced (``ToolResult``), and an
action waiting for a person's approval (``PendingAction``).

``ToolResult`` and ``PendingAction`` live in graph state and checkpoints, so they are listed in
``graph.state.STATE_TYPES``.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from bank_assistant.auth.principal import Permission

ToolSource = Literal["mcp", "sandbox"]
Approval = Literal["not_needed", "approved", "rejected"]


class ToolSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    title: str
    description: str
    parameters: dict[str, Any]  # JSON schema of the arguments
    permission: Permission
    needs_approval: bool = False
    source: ToolSource = "mcp"

    def as_llm_tool(self) -> dict[str, Any]:
        """The OpenAI-style function definition every LangChain chat model accepts."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolResult(BaseModel):
    id: str  # "T1", "T2", ...: what the answer cites, and how analysis code reads it
    tool: str
    title: str = ""
    args: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    output: str = ""  # what the LLM sees (truncated)
    data: Any = None  # the structured result, for analysis code (``data["T1"]``)
    error: str | None = None
    duration_ms: float = 0.0
    approval: Approval = "not_needed"
    step: int
    quarantined: bool = False  # output withheld: it carried instructions for the model = 0


class PendingAction(BaseModel):
    """A write the agent wants to make; the graph pauses until a person decides."""

    id: str  # the result id the action will get, e.g. "T3"
    tool: str
    title: str
    args: dict[str, Any]
    summary: str  # one line for the approval card, built from the arguments, not by the LLM
    step: int
    requested_at: str = Field(default_factory=lambda: dt.datetime.now(dt.UTC).isoformat())
