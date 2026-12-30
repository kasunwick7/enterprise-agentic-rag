"""The turn's time budget, shared by every node.

Each node has its own timeout, but their sum is larger than the turn's: planning (60 s) +
search (60 s) + research (180 s) + answer (180 s) > the 240 s turn. Without a shared budget a
slow research step can spend the whole turn, and then the *answer* is the step that times out,
so the user gets nothing at all for the work that did succeed. That is the cascade this
prevents: work before the answer may only spend the time left **minus a reserve for the
answer**; the supervisor stops dispatching when too little is left; the output guard skips its
optional checks rather than delay the answer.

The deadline is a context variable set by ``ChatService`` for the turn. LangGraph runs nodes as
tasks, which copy the context, so every node sees it. Outside a turn it is unset and nothing
is capped.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token

_deadline: ContextVar[float | None] = ContextVar("turn_deadline", default=None)


def start(seconds: float) -> Token[float | None]:
    """Begin a turn's budget; pass the result to :func:`end`."""
    return _deadline.set(time.monotonic() + seconds)


def end(token: Token[float | None]) -> None:
    try:
        _deadline.reset(token)
    except ValueError:  # closed from another context (async generator finalisation)
        _deadline.set(None)


@contextmanager
def turn_deadline(seconds: float) -> Iterator[None]:
    token = start(seconds)
    try:
        yield
    finally:
        end(token)


def remaining() -> float | None:
    """Seconds left in this turn, or ``None`` outside a turn."""
    deadline = _deadline.get()
    return None if deadline is None else deadline - time.monotonic()


def budget(reserve_s: float) -> float | None:
    """Seconds a step may use while keeping ``reserve_s`` for later steps (may be <= 0)."""
    left = remaining()
    return None if left is None else left - reserve_s


def has_time(needed_s: float, reserve_s: float = 0.0) -> bool:
    """Is there time for something taking ``needed_s``, keeping ``reserve_s`` back?"""
    left = budget(reserve_s)
    return left is None or left >= needed_s
