"""Runtime context: per-run, read-only facts that nodes need but the LLM must never write."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from bank_assistant.auth.principal import Principal


@dataclass(frozen=True)
class AgentContext:
    principal: Principal
    request_id: str
    # "Today" is injected rather than read inside nodes so tests and replays are deterministic
    # and the planner can resolve "last year" correctly.
    today: dt.date = field(default_factory=lambda: dt.datetime.now(dt.UTC).date())
