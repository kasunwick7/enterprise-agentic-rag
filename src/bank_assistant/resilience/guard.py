"""One wrapper for every outside call: breaker, fault injection, timeout, error translation.

    dep = Dependency("retrieval.dense", error=VectorStoreError, timeout_s=20, ...)
    matches = await dep.call(lambda: index.query(...))

Order matters:

1. An open breaker refuses at once (no timeout, no network), raising the caller's own error
   type mixed with :class:`CircuitOpenError`, so existing ``except EmbeddingError`` fallbacks
   still apply and nothing retries it.
2. Inside the timeout: an injected fault (if any), then the real call. A hung call or a
   ``timeout`` fault surfaces as the caller's error type, never a bare ``TimeoutError``.
3. The outcome is reported to the breaker. Cancellation is not a failure.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from bank_assistant.errors import AppError, CircuitOpenError, InjectedFaultError
from bank_assistant.graph.events import ActivityKind, emit
from bank_assistant.resilience import deadline
from bank_assistant.resilience.breaker import BreakerBoard, BreakerState, CircuitBreaker
from bank_assistant.resilience.faults import FaultInjector

_MIXED: dict[tuple[type[AppError], type[AppError]], type[AppError]] = {}


def error_for(base: type[AppError], marker: type[AppError]) -> type[AppError]:
    """``base`` that is also a ``marker`` (e.g. an EmbeddingError that is a CircuitOpenError)."""
    if issubclass(base, marker):
        return base
    if (base, marker) not in _MIXED:
        # The marker comes first, so its ``retryable`` and ``code`` win: an open circuit is
        # never retried at once, and the code says what happened. ``isinstance(e, base)`` holds.
        name = f"{base.__name__}{marker.__name__.removesuffix('Error')}"
        _MIXED[base, marker] = type(name, (marker, base), {})
    return _MIXED[base, marker]


@dataclass
class Dependency:
    name: str
    error: type[AppError]
    label: str = ""
    timeout_s: float | None = None
    breaker: CircuitBreaker | None = None
    faults: FaultInjector | None = None

    def __post_init__(self) -> None:
        self.label = self.label or self.name

    async def call[T](self, fn: Callable[[], Awaitable[T]]) -> T:
        breaker = self.breaker
        if breaker is not None and not breaker.allow():
            wait = breaker.retry_in()
            emit(
                ActivityKind.RESILIENCE,
                "resilience",
                f"Skipped {self.label}: paused after repeated failures"
                + (f" (retry in {wait:.0f} s)" if wait else ""),
                "failed",
                dependency=self.name,
                circuit="open",
            )
            raise error_for(self.error, CircuitOpenError)(
                f"{self.label}: circuit open after repeated failures",
                context={"dependency": self.name, "retry_in_s": round(wait, 1)},
            )
        try:
            async with asyncio.timeout(self.timeout_s):
                if self.faults is not None:
                    await self.faults.inject(self.name, self.timeout_s)
                result = await fn()
        except asyncio.CancelledError:
            if breaker is not None:
                breaker.release()
            raise
        except TimeoutError as exc:
            if breaker is not None:
                breaker.record(exc)
            raise self.error(
                f"{self.label} timed out after {self.timeout_s:g} s",
                context={"dependency": self.name},
            ) from exc
        except InjectedFaultError as exc:
            if breaker is not None:
                breaker.record(exc)
            raise error_for(self.error, InjectedFaultError)(
                str(exc), context={"dependency": self.name}
            ) from exc
        except Exception as exc:
            if breaker is not None:
                breaker.record(exc)
            raise
        if breaker is not None:
            breaker.record(None)
        return result


@dataclass
class Resilience:
    """The process-wide breakers and faults, handed to every adapter that calls out."""

    breakers: BreakerBoard
    faults: FaultInjector

    def __post_init__(self) -> None:
        self._announced: set[str] = set()

    def dependency(
        self,
        name: str,
        error: type[AppError],
        *,
        timeout_s: float | None,
        label: str = "",
    ) -> Dependency:
        breaker = self.breakers.get(name, label or name)
        if breaker is not None and breaker.on_change is None:
            breaker.on_change = _announce
        return Dependency(
            name, error, label=label, timeout_s=timeout_s, breaker=breaker, faults=self.faults
        )

    @classmethod
    def disabled(cls) -> Resilience:
        """No breakers, no faults: every call goes straight through (tests, scripts)."""
        return cls(BreakerBoard(enabled=False), FaultInjector(enabled=False))


def _announce(breaker: CircuitBreaker, previous: BreakerState) -> None:
    if breaker.state is BreakerState.OPEN:
        emit(
            ActivityKind.RESILIENCE,
            "resilience",
            f"{breaker.label} failed {breaker.consecutive_failures}x in a row: "
            f"pausing calls for {breaker.recovery_s:g} s",
            "failed",
            dependency=breaker.name,
            circuit="open",
        )
    elif breaker.state is BreakerState.CLOSED and previous is not BreakerState.CLOSED:
        emit(
            ActivityKind.RESILIENCE,
            "resilience",
            f"{breaker.label} recovered: calls resumed",
            "completed",
            dependency=breaker.name,
            circuit="closed",
        )


class TurnBudgetError(AppError):
    """A step was stopped so the answer keeps its share of the turn's time (deadline.py)."""

    code = "turn_budget_exhausted"
    http_status = 504
    retryable = False  # retrying would spend the time the budget is protecting
    default_user_message = "Part of the work was skipped to answer in time."


def resilient_node(
    name: str,
    fn: Callable[..., Any],
    *,
    faults: FaultInjector | None,
    reserve_s: float | None,
) -> Callable[..., Any]:
    """Wrap a graph node: injected faults at entry, and a cap of (time left - ``reserve_s``).

    The wrapper keeps the node's signature (``__wrapped__``), so LangGraph still injects
    ``runtime``/``config`` exactly as before.
    """

    async def node(*args: Any, **kwargs: Any) -> Any:
        cap = deadline.budget(reserve_s) if reserve_s is not None else None
        if cap is not None and cap <= 0:
            emit(
                ActivityKind.RESILIENCE,
                name,
                f"Skipped {name}: the time left is kept for the answer",
                "failed",
            )
            raise TurnBudgetError(f"{name} skipped: {reserve_s:g} s kept for the answer")
        timeout = asyncio.timeout(cap)
        try:
            async with timeout:
                if faults is not None:
                    await faults.inject(f"node.{name}", cap)
                result = fn(*args, **kwargs)
                if inspect.isawaitable(result):
                    result = await result
                return result
        except TimeoutError:
            if timeout.expired() and cap is not None:
                emit(
                    ActivityKind.RESILIENCE,
                    name,
                    f"Stopped {name} to keep time for the answer",
                    "failed",
                )
                raise TurnBudgetError(f"{name} stopped after {cap:.0f} s (turn budget)") from None
            raise

    node.__name__ = node.__qualname__ = name
    node.__doc__ = getattr(fn, "__doc__", None)
    node.__wrapped__ = fn  # type: ignore[attr-defined]
    return node
