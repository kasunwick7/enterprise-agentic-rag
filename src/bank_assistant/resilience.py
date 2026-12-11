"""Shared resilience helpers: deciding what is worth retrying.

Retrying is only useful for *transient* failures (rate limits, timeouts, 5xx). Retrying a 400
("invalid request") or a 401 ("bad key") just wastes time and quota, and hides the real error.
SDKs signal status in different ways (``status_code``, ``code``, ``status``), so we inspect all
of them. Circuit breakers will build on this in the resilience phase.
"""

from __future__ import annotations

import asyncio

from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from bank_assistant.errors import AppError

TRANSIENT_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def _status_of(exc: BaseException) -> int | None:
    for attr in ("status_code", "status", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def is_transient(exc: BaseException) -> bool:
    if isinstance(exc, AppError):
        return exc.retryable
    if isinstance(exc, TimeoutError | asyncio.TimeoutError | ConnectionError):
        return True
    status = _status_of(exc)
    return status in TRANSIENT_STATUS if status is not None else False


def retrying(attempts: int = 4, max_wait_s: float = 20.0) -> AsyncRetrying:
    """Exponential backoff with jitter. Jitter spreads retries from many clients over time, so
    they don't all hit a recovering service at the same instant (the 'thundering herd')."""
    return AsyncRetrying(
        stop=stop_after_attempt(attempts),
        wait=wait_exponential_jitter(initial=1, max=max_wait_s),
        retry=retry_if_exception(is_transient),
        reraise=True,
    )
