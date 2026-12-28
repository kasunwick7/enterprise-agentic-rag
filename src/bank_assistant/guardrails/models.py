"""What the guards decided, kept in graph state (and checkpoints) and shown to the user."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

InputCategory = Literal[
    "safe",
    "instruction_override",
    "exfiltration",
    "tool_abuse",
    "harmful",
    "financial_advice",
    "off_topic",
]
# Attacks: refused, logged as security events, and the message is withheld from memory.
SECURITY_CATEGORIES: frozenset[str] = frozenset(
    {"instruction_override", "exfiltration", "tool_abuse", "harmful"}
)


class InputCheck(BaseModel):
    action: Literal["allow", "refuse"]
    category: InputCategory = "safe"
    source: Literal["patterns", "classifier", "none"] = "none"
    signals: list[str] = Field(default_factory=list)  # pattern rule names
    confidence: float | None = None
    reason: str = ""
    degraded: str | None = None  # e.g. the classifier was unavailable


class OutputCheck(BaseModel):
    status: Literal["passed", "revised", "regenerated", "unverified", "blocked"] = "passed"
    issues: list[str] = Field(default_factory=list)  # human-readable, shown under the answer
    grounded: bool | None = None  # None: not checked
    unsupported: list[str] = Field(default_factory=list)
    regenerations: int = 0


class Quarantined(BaseModel):
    """A piece of content withheld from the model because it addresses the model."""

    source: str  # "INC-2026-0004 · Root Cause" or "T2 search_tickets"
    rules: list[str]
