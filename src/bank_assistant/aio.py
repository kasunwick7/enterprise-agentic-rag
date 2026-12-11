"""Event-loop choice for our entry points.

psycopg's async driver (the Postgres checkpointer) cannot run on Windows' default
``ProactorEventLoop``; it needs the selector loop. Linux and macOS (and so the Docker images)
use the selector loop already. Every ``asyncio.run`` in a CLI goes through :func:`run`, and the
API passes :data:`UVICORN_LOOP` to uvicorn.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable, Coroutine
from typing import Any

UVICORN_LOOP = "asyncio:SelectorEventLoop" if sys.platform == "win32" else "auto"


def loop_factory() -> Callable[[], asyncio.AbstractEventLoop] | None:
    return asyncio.SelectorEventLoop if sys.platform == "win32" else None


def run[T](main: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(main, loop_factory=loop_factory())


def ensure_selector_loop(component: str) -> None:
    """Fail with a clear message instead of psycopg's mid-connection error."""
    loop = asyncio.get_running_loop()
    if sys.platform == "win32" and isinstance(loop, asyncio.ProactorEventLoop):
        from bank_assistant.errors import ConfigurationError

        raise ConfigurationError(
            f"{component} needs the selector event loop on Windows; start it through "
            "bank_assistant.aio.run (or uvicorn with loop=bank_assistant.aio.UVICORN_LOOP)"
        )
