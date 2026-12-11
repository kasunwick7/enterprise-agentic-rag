"""Composition root: open every resource the assistant needs, wire them, close them cleanly."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from bank_assistant.config import Settings
from bank_assistant.graph.builder import GraphDeps, compile_graph
from bank_assistant.graph.memory import open_checkpointer
from bank_assistant.graph.service import ChatService, HealthCheck
from bank_assistant.limits.locks import LocalTurnLocks, RedisTurnLocks, TurnLocks
from bank_assistant.limits.ratelimit import (
    MemoryRateLimiter,
    RateLimiter,
    RedisRateLimiter,
    ResilientRateLimiter,
)
from bank_assistant.limits.redis_client import open_redis
from bank_assistant.llm import LLMFactory
from bank_assistant.observability import configure_tracing
from bank_assistant.retrieval.factory import build_retriever, open_indexes


@asynccontextmanager
async def open_assistant(settings: Settings) -> AsyncIterator[ChatService]:
    configure_tracing(settings)
    llm = LLMFactory(settings)
    llm.validate_all()  # fail at startup, not on the first question
    async with AsyncExitStack() as stack:
        indexes = await stack.enter_async_context(open_indexes(settings))
        saver = await stack.enter_async_context(open_checkpointer(settings.memory))
        deps = GraphDeps(settings=settings, llm=llm, retriever=build_retriever(settings, indexes))
        checks: dict[str, HealthCheck] = {
            "checkpointer": lambda: saver.aget_tuple({"configurable": {"thread_id": "health"}}),
        }
        if indexes.dense is not None:
            checks["vector_store"] = indexes.dense.namespace_counts

        turn_locks: TurnLocks = LocalTurnLocks()
        rate_limiter: RateLimiter = MemoryRateLimiter()
        if settings.redis.url is not None:
            client = await stack.enter_async_context(open_redis(settings.redis))
            checks["redis"] = client.ping
            # A lock outlives the longest possible turn, then expires on its own.
            ttl_s = settings.graph.turn_timeout_s + 30
            turn_locks = RedisTurnLocks(client, ttl_s)
            if settings.rate_limit.backend == "redis":
                rate_limiter = ResilientRateLimiter(
                    RedisRateLimiter(client), retry_after_s=settings.rate_limit.redis_retry_after_s
                )
        yield ChatService(
            compile_graph(deps, saver),
            settings,
            health_checks=checks,
            turn_locks=turn_locks,
            rate_limiter=rate_limiter,
        )
