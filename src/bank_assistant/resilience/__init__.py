"""Resilience (ADR 010): retries, circuit breakers, fault injection and the turn deadline.

- ``retry``: what is worth retrying, and backoff with jitter.
- ``breaker``: stop calling a dependency that keeps failing, try again after a pause.
- ``faults``: make a named dependency fail on purpose (dev and test only) to rehearse outages.
- ``guard``: one wrapper that applies all three, plus a timeout, to a call.
- ``deadline``: the turn's time budget, so a slow step cannot starve the answer.
"""

from bank_assistant.resilience.retry import TRANSIENT_STATUS, is_transient, retrying

__all__ = ["TRANSIENT_STATUS", "is_transient", "retrying"]
