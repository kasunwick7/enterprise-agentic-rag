"""The circuit breaker's state machine, on a fake clock."""

from __future__ import annotations

from bank_assistant.errors import InvalidRequestError, LLMError
from bank_assistant.resilience.breaker import BreakerBoard, BreakerState, CircuitBreaker


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def breaker(clock: Clock) -> CircuitBreaker:
    return CircuitBreaker("dep", failure_threshold=3, recovery_s=30, clock=clock)


def fail(b: CircuitBreaker, exc: BaseException | None = None) -> None:
    assert b.allow()
    b.record(exc or TimeoutError())


def test_opens_after_consecutive_transient_failures() -> None:
    clock = Clock()
    b = breaker(clock)
    fail(b)
    fail(b)
    assert b.state is BreakerState.CLOSED
    fail(b)
    assert b.state is BreakerState.OPEN
    assert not b.allow()
    assert b.rejected == 1
    assert b.retry_in() == 30


def test_a_success_resets_the_count() -> None:
    b = breaker(Clock())
    fail(b)
    fail(b)
    assert b.allow()
    b.record(None)
    fail(b)
    fail(b)
    assert b.state is BreakerState.CLOSED


def test_non_transient_errors_mean_the_service_answered() -> None:
    b = breaker(Clock())
    for _ in range(5):
        fail(b, InvalidRequestError("bad input"))
    assert b.state is BreakerState.CLOSED
    assert b.total_failures == 0
    for _ in range(3):
        fail(b, LLMError("503"))  # dependency errors are transient
    assert b.state is BreakerState.OPEN


def test_half_open_allows_one_trial_then_closes_or_reopens() -> None:
    clock = Clock()
    b = breaker(clock)
    for _ in range(3):
        fail(b)
    clock.now += 30
    assert b.allow()  # the trial
    assert b.state is BreakerState.HALF_OPEN
    assert not b.allow()  # only one at a time
    b.record(ConnectionError())
    assert b.state is BreakerState.OPEN  # one failed trial reopens it
    assert b.retry_in() == 30

    clock.now += 30
    assert b.allow()
    b.record(None)
    assert b.state is BreakerState.CLOSED
    assert b.allow()


def test_a_cancelled_trial_frees_the_slot() -> None:
    clock = Clock()
    b = breaker(clock)
    for _ in range(3):
        fail(b)
    clock.now += 30
    assert b.allow()
    b.release()
    assert b.allow()  # the next caller may try at once


def test_transitions_are_reported() -> None:
    seen: list[tuple[str, str]] = []
    b = breaker(Clock())
    b.on_change = lambda br, prev: seen.append((prev.value, br.state.value))
    for _ in range(3):
        fail(b)
    b.reset()
    assert seen == [("closed", "open"), ("open", "closed")]


def test_board_creates_shares_and_reports_breakers() -> None:
    board = BreakerBoard(failure_threshold=1, recovery_s=5)
    a = board.get("llm.router.primary", "router model")
    assert a is board.get("llm.router.primary")
    assert a is not None
    a.record(TimeoutError())
    assert board.open_names() == ["llm.router.primary"]
    [snap] = board.snapshot()
    assert snap["label"] == "router model"
    assert snap["state"] == "open"
    assert snap["last_error"].startswith("TimeoutError")
    board.reset()
    assert board.open_names() == []
    assert BreakerBoard(enabled=False).get("x") is None
