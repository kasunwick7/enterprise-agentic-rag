"""Circuit breaker: stop hammering a dependency that keeps failing.

Without one, an outage makes *every* request pay the full timeout and retry budget before its
fallback runs, and the retries add load to a service that is already struggling. With one:

    closed ──(N transient failures in a row)──▶ open ──(recovery_s passes)──▶ half-open
       ▲                                         │ calls refused at once          │ one trial call
       └──────────────(trial succeeds)───────────┴──────(trial fails)─────────────┘

Only *transient* failures count (timeouts, 429, 5xx, connection errors; see retry.py). A 400 or
a bad key means the service answered, so it counts as reachable.

Breakers are per process. Each API replica learns about an outage on its own within
``failure_threshold`` calls; sharing state through Redis would make Redis a dependency of
every call, which is the failure coupling a breaker exists to prevent.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from enum import StrEnum
from typing import Any

from bank_assistant.logging_setup import get_logger
from bank_assistant.resilience.retry import is_transient

log = get_logger(__name__)


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 3,
        recovery_s: float = 30.0,
        label: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.label = label or name
        self.failure_threshold = failure_threshold
        self.recovery_s = recovery_s
        self._clock = clock
        self.state = BreakerState.CLOSED
        self.consecutive_failures = 0
        self.opened_at: float | None = None
        self.trial_in_flight = False
        self.total_failures = 0
        self.rejected = 0
        self.last_error: str | None = None
        self.on_change: Callable[[CircuitBreaker, BreakerState], None] | None = None

    # --- decisions ----------------------------------------------------------------------------

    def allow(self) -> bool:
        """May a call go ahead now? In half-open, only one trial call at a time."""
        if self.state is BreakerState.CLOSED:
            return True
        if self.state is BreakerState.OPEN:
            if self.retry_in() > 0:
                self.rejected += 1
                return False
            self._move(BreakerState.HALF_OPEN)
        if self.trial_in_flight:
            self.rejected += 1
            return False
        self.trial_in_flight = True
        return True

    def retry_in(self) -> float:
        """Seconds until an open breaker lets a trial call through (0 when not open)."""
        if self.state is not BreakerState.OPEN or self.opened_at is None:
            return 0.0
        return max(0.0, self.opened_at + self.recovery_s - self._clock())

    # --- outcomes -----------------------------------------------------------------------------

    def record(self, exc: BaseException | None) -> None:
        """Report how an allowed call ended: ``None`` for success."""
        self.trial_in_flight = False
        if exc is None or not is_transient(exc):
            self.consecutive_failures = 0
            if self.state is not BreakerState.CLOSED:
                self._move(BreakerState.CLOSED)
            return
        self.total_failures += 1
        self.consecutive_failures += 1
        self.last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
        if self.state is BreakerState.HALF_OPEN or (
            self.consecutive_failures >= self.failure_threshold
        ):
            self.opened_at = self._clock()
            self._move(BreakerState.OPEN)

    def release(self) -> None:
        """The call ended without a verdict (cancelled): free the half-open trial slot."""
        self.trial_in_flight = False
        if self.state is BreakerState.HALF_OPEN:
            self.opened_at = self._clock() - self.recovery_s  # let the next call try at once
            self.state = BreakerState.OPEN

    def reset(self) -> None:
        self.consecutive_failures = 0
        self.trial_in_flight = False
        self.opened_at = None
        if self.state is not BreakerState.CLOSED:
            self._move(BreakerState.CLOSED)

    def _move(self, state: BreakerState) -> None:
        previous, self.state = self.state, state
        log.warning(
            "circuit_" + state.value,
            dependency=self.name,
            previous=previous.value,
            failures=self.consecutive_failures,
            last_error=self.last_error,
        )
        if state is BreakerState.CLOSED:
            self.opened_at = None
        if self.on_change is not None:
            self.on_change(self, previous)

    def snapshot(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "state": self.state.value,
            "consecutive_failures": self.consecutive_failures,
            "total_failures": self.total_failures,
            "rejected": self.rejected,
            "retry_in_s": round(self.retry_in(), 1),
            "last_error": self.last_error,
        }


class BreakerBoard:
    """Every breaker in the process, created on first use with the shared settings."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        recovery_s: float = 30.0,
        enabled: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_s = recovery_s
        self.enabled = enabled
        self._clock = clock
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, name: str, label: str | None = None) -> CircuitBreaker | None:
        if not self.enabled:
            return None
        if name not in self._breakers:
            self._breakers[name] = CircuitBreaker(
                name,
                failure_threshold=self.failure_threshold,
                recovery_s=self.recovery_s,
                label=label,
                clock=self._clock,
            )
        return self._breakers[name]

    def snapshot(self) -> list[dict[str, Any]]:
        return [b.snapshot() for _, b in sorted(self._breakers.items())]

    def open_names(self) -> list[str]:
        return [n for n, b in sorted(self._breakers.items()) if b.state is not BreakerState.CLOSED]

    def reset(self) -> None:
        for breaker in self._breakers.values():
            breaker.reset()
