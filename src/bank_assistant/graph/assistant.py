"""Composition root: open every resource the assistant needs, wire them, close them cleanly."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from bank_assistant.config import Settings
from bank_assistant.graph.builder import GraphDeps, compile_graph
from bank_assistant.graph.memory import open_checkpointer
from bank_assistant.graph.service import ChatService, HealthCheck
from bank_assistant.llm import LLMFactory
from bank_assistant.observability import configure_tracing
from bank_assistant.retrieval.factory import build_retriever, open_indexes


@asynccontextmanager
async def open_assistant(settings: Settings) -> AsyncIterator[ChatService]:
    configure_tracing(settings)
    llm = LLMFactory(settings)
    llm.validate_all()  # fail at startup, not on the first question
    async with open_indexes(settings) as indexes, open_checkpointer(settings.memory) as saver:
        deps = GraphDeps(settings=settings, llm=llm, retriever=build_retriever(settings, indexes))
        dense = indexes.dense
        checks: dict[str, HealthCheck] = {
            "checkpointer": lambda: saver.aget_tuple({"configurable": {"thread_id": "health"}}),
        }
        if dense is not None:
            checks["vector_store"] = dense.namespace_counts
        yield ChatService(compile_graph(deps, saver), settings, health_checks=checks)
