"""One way to open a Postgres pool for LangGraph's savers and stores."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from pydantic import SecretStr

from bank_assistant.aio import ensure_selector_loop
from bank_assistant.errors import ConfigurationError


@asynccontextmanager
async def open_pool(url: SecretStr | None, *, max_size: int, purpose: str) -> AsyncIterator[Any]:
    """A connection pool rather than one connection: concurrent turns each borrow one.

    ``autocommit`` and ``dict_row`` are what LangGraph expects; ``prepare_threshold=0`` turns
    off server-side prepared statements, which break behind PgBouncer-style poolers.
    """
    if url is None:
        raise ConfigurationError("MEMORY__POSTGRES_URL is not set")
    ensure_selector_loop(purpose)
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        url.get_secret_value(),
        min_size=1,
        max_size=max_size,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    try:
        await pool.open(wait=True, timeout=10)
    except Exception as exc:
        raise ConfigurationError(f"cannot connect to Postgres: {exc}") from exc
    try:
        yield pool
    finally:
        await pool.close()
