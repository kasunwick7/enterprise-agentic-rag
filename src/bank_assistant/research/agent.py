"""The ``research_agent`` node of the main graph: runs the research subgraph on the planned
task and turns its report into evidence the response agent can cite."""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any

from langgraph.runtime import Runtime

from bank_assistant.config import ResearchSettings
from bank_assistant.graph.context import AgentContext
from bank_assistant.graph.events import ActivityKind, emit
from bank_assistant.knowledge.document_store import DocumentStore, StoredDocument
from bank_assistant.llm import ModelHandle
from bank_assistant.research.graph import (
    NODE,
    ResearchDeps,
    ResearchGraph,
    reset_budget,
    start_budget,
)
from bank_assistant.research.models import ResearchReport, Section
from bank_assistant.research.workspace import bridge_search
from bank_assistant.retrieval.hybrid import Evidence, Scores


class DocumentCache:
    """The parsed corpus, reloaded at most every ``ttl_s`` (it only changes on ingestion)."""

    def __init__(self, store: DocumentStore, ttl_s: float = 300.0) -> None:
        self.store, self.ttl_s = store, ttl_s
        self._docs: list[StoredDocument] = []
        self._loaded = float("-inf")
        self._lock = asyncio.Lock()

    async def __call__(self) -> list[StoredDocument]:
        async with self._lock:
            if time.monotonic() - self._loaded > self.ttl_s:
                self._docs = await self.store.list_all()
                self._loaded = time.monotonic()
            return self._docs


def section_evidence(section: Section) -> Evidence:
    slug = re.sub(r"[^a-z0-9]+", "-", section.heading.lower()).strip("-")
    return Evidence(
        chunk_id=f"{section.doc_id}#{slug}",
        doc_id=section.doc_id,
        title=section.title,
        section=section.heading,
        document_type=section.document_type,
        department=section.department,
        access_level=section.access_level,
        created_date=section.created_date,
        page_start=section.page_start,
        page_end=section.page_end,
        text=section.text,
        # Selected by the research agent rather than ranked: no relevance score.
        scores=Scores(fused=0.0, rerank=None),
    )


class ResearchAgent:
    def __init__(
        self,
        worker: ModelHandle,
        store: DocumentStore,
        retriever: Any,
        settings: ResearchSettings,
        bank_name: str,
        search_timeout_s: float = 30.0,
    ) -> None:
        self.settings = settings

        def search_for(ctx: AgentContext) -> Any:
            if settings.max_search_calls == 0:
                return None
            return bridge_search(
                retriever, ctx.principal.clearance, asyncio.get_running_loop(), search_timeout_s
            )

        self.research = ResearchGraph(
            ResearchDeps(
                settings=settings,
                worker=worker,
                load_documents=DocumentCache(store),
                search_for=search_for,
                bank_name=bank_name,
            )
        )

    async def __call__(self, state: Any, runtime: Runtime[AgentContext]) -> dict[str, Any]:
        step = state.get("active_step")
        question = (step.task if step else None) or ""
        if not question:
            return {}
        emit(ActivityKind.RESEARCH, NODE, f"Researching: {question}", "started", task=question)
        token = start_budget(self.settings.max_llm_calls)
        try:
            result = await self.research.graph.ainvoke(
                {"question": question, "depth": 0}, context=runtime.context
            )
        finally:
            reset_budget(token)
        report: ResearchReport = result["report"]
        return {"research": report, "evidence": [section_evidence(s) for s in report.sections]}
