"""Composition root: open every resource the assistant needs, wire them, close them cleanly."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from bank_assistant.config import Settings
from bank_assistant.errors import MemoryStoreError
from bank_assistant.feedback.service import FeedbackService, langsmith_scorer
from bank_assistant.graph.builder import GraphDeps, compile_graph
from bank_assistant.graph.memory import open_checkpointer
from bank_assistant.graph.service import ChatService, HealthCheck
from bank_assistant.knowledge.document_store import JsonDocumentStore
from bank_assistant.limits.locks import LocalTurnLocks, RedisTurnLocks, TurnLocks
from bank_assistant.limits.ratelimit import (
    MemoryRateLimiter,
    RateLimiter,
    RedisRateLimiter,
    ResilientRateLimiter,
)
from bank_assistant.limits.redis_client import open_redis
from bank_assistant.llm import LLMFactory
from bank_assistant.logging_setup import get_logger
from bank_assistant.memory.store import UserMemory, open_store, store_embeddings
from bank_assistant.observability import configure_tracing, tracing_client
from bank_assistant.resilience.breaker import BreakerBoard
from bank_assistant.resilience.faults import FaultInjector
from bank_assistant.resilience.guard import Resilience
from bank_assistant.retrieval.embeddings import build_embedder
from bank_assistant.retrieval.factory import build_retriever, open_indexes
from bank_assistant.tools.executor import ToolExecutor
from bank_assistant.tools.mcp_client import McpToolSource
from bank_assistant.tools.sandbox import DockerSandbox, ServiceSandbox, build_sandbox, guard_sandbox

log = get_logger(__name__)


def build_resilience(settings: Settings) -> Resilience:
    r = settings.resilience
    faults = FaultInjector(enabled=settings.fault_injection_allowed, slow_s=r.slow_fault_s)
    if r.faults:
        faults.set(r.faults)
    return Resilience(
        BreakerBoard(
            failure_threshold=r.failure_threshold,
            recovery_s=r.recovery_s,
            enabled=r.breakers_enabled,
        ),
        faults,
    )


def build_tools(
    settings: Settings, checks: dict[str, HealthCheck], resilience: Resilience | None = None
) -> ToolExecutor | None:
    t = settings.tools
    if not t.enabled:
        return None
    mcp: McpToolSource | None = None
    if t.mcp.actor_secret is None:
        log.warning("mcp_disabled", reason="TOOLS__MCP__ACTOR_SECRET is not set")
    else:
        mcp = McpToolSource(
            t.mcp.url,
            timeout_s=t.mcp.timeout_s,
            catalog_ttl_s=t.mcp.catalog_ttl_s,
            resilience=resilience,
        )
        checks["mcp_server"] = mcp.ping
    sandbox = build_sandbox(t.sandbox)
    if isinstance(sandbox, (DockerSandbox, ServiceSandbox)):
        checks["sandbox"] = sandbox.ping
    if sandbox is not None and resilience is not None:
        sandbox = guard_sandbox(sandbox, resilience, t.sandbox.timeout_s)
    return ToolExecutor(t, mcp=mcp, sandbox=sandbox)


@asynccontextmanager
async def open_assistant(settings: Settings) -> AsyncIterator[ChatService]:
    configure_tracing(settings)
    resilience = build_resilience(settings)
    llm = LLMFactory(settings, resilience=resilience)
    llm.validate_all()  # fail at startup, not on the first question
    async with AsyncExitStack() as stack:
        indexes = await stack.enter_async_context(open_indexes(settings))
        saver = await stack.enter_async_context(open_checkpointer(settings.memory))
        embedder = build_embedder(settings)
        long_term = settings.memory.long_term
        store = await stack.enter_async_context(
            open_store(
                settings.memory,
                store_embeddings(embedder, resilience, long_term.recall_timeout_s)
                if long_term.enabled
                else None,
                settings.embedding.dimensions,
            )
        )
        store_dep = resilience.dependency(
            "memory.store",
            MemoryStoreError,
            timeout_s=long_term.recall_timeout_s,
            label="memory store",
        )
        memory = UserMemory(store, settings.memory, store_dep) if long_term.enabled else None
        langsmith = tracing_client(settings)
        feedback = FeedbackService(
            store,
            dep=store_dep,
            memory=memory,
            score_trace=(
                langsmith_scorer(langsmith, settings.langsmith_project)
                if langsmith is not None
                else None
            ),
        )
        checks: dict[str, HealthCheck] = {
            "checkpointer": lambda: saver.aget_tuple({"configurable": {"thread_id": "health"}}),
            "memory_store": lambda: store.aget(("health",), "ping"),
        }
        deps = GraphDeps(
            settings=settings,
            llm=llm,
            retriever=build_retriever(settings, indexes, embedder=embedder, resilience=resilience),
            tools=build_tools(settings, checks, resilience),
            documents=JsonDocumentStore(settings.ingestion.documents_dir),
            resilience=resilience,
            memory=memory,
        )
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
            resilience=resilience,
            memory=memory,
            feedback=feedback,
        )
