"""Fault injection: make a named dependency fail on purpose, to rehearse an outage.

Every outside call and every graph node has a hierarchical name (``retrieval.dense``,
``llm.synthesizer.primary``, ``mcp``, ``node.research_agent``). A fault names a target and how
it fails::

    retrieval.dense               the dense index raises (like a Pinecone 503)
    mcp:timeout                   MCP calls hang until their timeout fires
    llm.primary:error@0.5         every slot's primary model fails half the time
    node.research_agent           the research agent crashes on entry

Modes: ``error`` (default), ``timeout`` (hangs, so the real timeout path runs), ``slow``
(adds a delay, then succeeds). ``@rate`` makes it intermittent.

Faults run inside the same timeouts, retries, breakers and fallbacks as real failures, so a
drill exercises the production code paths, not a simulation of them. They are refused when
``ENVIRONMENT=prod`` (config validation and :class:`FaultInjector`).
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Literal

from bank_assistant.errors import ConfigurationError, InjectedFaultError
from bank_assistant.graph.events import ActivityKind, emit
from bank_assistant.logging_setup import get_logger

log = get_logger(__name__)

FaultMode = Literal["error", "timeout", "slow"]
MODES: tuple[FaultMode, ...] = ("error", "timeout", "slow")

# Friendly names for groups of targets.
ALIASES: dict[str, tuple[str, ...]] = {
    "llm.primary": ("llm.*.primary",),
    "vector_db": ("retrieval.dense", "retrieval.sparse"),
    "pinecone": (
        "retrieval.embedding",
        "retrieval.dense",
        "retrieval.sparse",
        "retrieval.reranker",
    ),
}
ROOTS = ("llm", "retrieval", "mcp", "sandbox", "memory", "node", "vector_db", "pinecone")

# What a person can pick in the UI, with what each drill demonstrates.
CATALOG: dict[str, str] = {
    "llm.primary": "Primary models fail: every slot falls back to its backup model",
    "llm.router": "Planner down: a direct search with the user's own words",
    "llm.synthesizer": "Answer models down: a deterministic answer listing the sources",
    "llm.guard": "Guard model down: pattern-only input check, answer unchecked",
    "retrieval.dense": "Dense index down: keyword (sparse) search only",
    "retrieval.sparse": "Sparse index down: semantic (dense) search only",
    "retrieval.embedding": "Embedding down: semantic search skipped",
    "retrieval.reranker": "Reranker down: fused ranking instead",
    "vector_db": "Both indexes down: answered without documents, said so",
    "mcp": "MCP server down: tools unavailable, documents still used",
    "mcp:timeout": "MCP hangs: the tool call times out, the turn continues",
    "sandbox": "Python sandbox fails: the analysis step reports the error",
    "memory.store": "Memory store down: answers without saved notes, feedback unavailable",
    "node.research_agent": "Research agent crashes: falls back to a direct search",
    "node.tool_agent": "Tool agent crashes: answered from documents",
    "node.supervisor": "Supervisor crashes: answers with whatever was gathered",
    "node.output_guard": "Output guard crashes: answer kept, marked unverified",
}


@dataclass(frozen=True)
class Fault:
    target: str
    mode: FaultMode = "error"
    rate: float = 1.0

    @property
    def patterns(self) -> tuple[str, ...]:
        return ALIASES.get(self.target, (self.target,))

    def matches(self, name: str) -> bool:
        return any(
            fnmatchcase(name, p) or name.startswith(p + ".") or fnmatchcase(name, p + ".*")
            for p in self.patterns
        )

    def __str__(self) -> str:
        text = self.target if self.mode == "error" else f"{self.target}:{self.mode}"
        return text if self.rate >= 1 else f"{text}@{self.rate:g}"


def parse_faults(spec: str | Sequence[str]) -> list[Fault]:
    """Parse ``"retrieval.dense, mcp:timeout, llm.primary@0.5"``. Raises ``ValueError``."""
    items = spec.split(",") if isinstance(spec, str) else list(spec)
    faults: list[Fault] = []
    for raw in (i.strip() for i in items):
        if not raw:
            continue
        rest, _, rate_text = raw.partition("@")
        target, _, mode = rest.partition(":")
        target, mode = target.strip(), (mode.strip() or "error")
        if target.split(".")[0] not in ROOTS:
            raise ValueError(f"unknown fault target {target!r} (roots: {', '.join(ROOTS)})")
        if mode not in MODES:
            raise ValueError(f"unknown fault mode {mode!r} (modes: {', '.join(MODES)})")
        try:
            rate = float(rate_text) if rate_text else 1.0
        except ValueError:
            raise ValueError(f"fault rate must be a number in {raw!r}") from None
        if not 0 < rate <= 1:
            raise ValueError(f"fault rate must be in (0, 1] in {raw!r}")
        faults.append(Fault(target, mode, rate))
    return faults


@dataclass
class FaultInjector:
    """The faults active in this process. Changed at run time by an admin (dev/test only)."""

    faults: list[Fault] = field(default_factory=list)
    enabled: bool = True  # False in prod: nothing can be injected, ever
    slow_s: float = 3.0
    hang_s: float = 3600.0  # "timeout" with no timeout around it: the turn timeout ends it
    random: Callable[[], float] = random.random
    hits: dict[str, int] = field(default_factory=dict)

    def set(self, faults: str | Sequence[str] | Sequence[Fault]) -> list[Fault]:
        if not self.enabled:
            raise ConfigurationError("fault injection is disabled in production")
        parsed = (
            list(faults)
            if faults and all(isinstance(f, Fault) for f in faults)
            else parse_faults(faults)  # type: ignore[arg-type]
        )
        self.faults = parsed  # type: ignore[assignment]
        self.hits = {}
        log.warning("faults_set", faults=[str(f) for f in self.faults])
        return self.faults

    def clear(self) -> None:
        if self.faults:
            log.warning("faults_cleared")
        self.faults, self.hits = [], {}

    @property
    def spec(self) -> str:
        return ",".join(str(f) for f in self.faults)

    def find(self, name: str) -> Fault | None:
        if not self.enabled:
            return None
        for fault in self.faults:
            if fault.matches(name) and (fault.rate >= 1 or self.random() < fault.rate):
                return fault
        return None

    async def inject(self, name: str, timeout_s: float | None = None) -> None:
        """Fail, hang or slow down if a fault targets ``name``; otherwise return at once."""
        fault = self.find(name)
        if fault is None:
            return
        self.hits[str(fault)] = self.hits.get(str(fault), 0) + 1
        log.warning("fault_injected", dependency=name, fault=str(fault))
        emit(
            ActivityKind.RESILIENCE,
            "resilience",
            f"Injected fault: {name} ({fault.mode})",
            "failed" if fault.mode != "slow" else "info",
            dependency=name,
            fault=str(fault),
            injected=True,
        )
        if fault.mode == "error":
            raise InjectedFaultError(f"injected fault on {name}")
        if fault.mode == "slow":
            await asyncio.sleep(self.slow_s)
            return
        # "timeout": hang past the caller's timeout so its real timeout handling runs.
        await asyncio.sleep(timeout_s + 1.0 if timeout_s is not None else self.hang_s)
