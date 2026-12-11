"""The shared Redis connection pool."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import redis.asyncio as redis

from bank_assistant.config import RedisSettings
from bank_assistant.errors import ConfigurationError


@asynccontextmanager
async def open_redis(settings: RedisSettings) -> AsyncIterator[redis.Redis]:
    if settings.url is None:
        raise ConfigurationError("REDIS__URL is not set")
    client = redis.Redis.from_url(
        settings.url.get_secret_value(),
        socket_timeout=settings.timeout_s,
        socket_connect_timeout=settings.timeout_s,
        health_check_interval=30,
        decode_responses=False,
    )
    try:
        yield client
    finally:
        await client.aclose()
