"""Retrieval agent: run the planned searches in parallel, within the caller's clearance.

Narrow contract: it reads only ``active_step`` and writes only ``evidence``, ``retrievals`` and
``errors``. Partial failure (one query of three failing) keeps the other results and is
recorded; the supervisor and the response agent see it and can say results may be incomplete.
"""

from __future__ import annotations

import asyncio
import time
from typing import Protocol

from langgraph.runtime import Runtime

from bank_assistant.auth.principal import Permission
from bank_assistant.errors import AuthorizationError
from bank_assistant.graph.context import AgentContext
from bank_assistant.graph.events import ActivityKind, emit
from bank_assistant.graph.state import AgentError, AgentState, RetrievalLog, SearchTask, agent_error
from bank_assistant.guardrails.models import Quarantined
from bank_assistant.guardrails.screening import report_quarantine, screen_evidence
from bank_assistant.knowledge.models import AccessLevel
from bank_assistant.retrieval.filters import SearchFilters
from bank_assistant.retrieval.hybrid import Evidence, RetrievalResult

NODE = "retrieval_agent"


class Retriever(Protocol):
    """What this agent needs from search (the HybridRetriever, or a fake in tests)."""

    async def search(
        self,
        query: str,
        *,
        clearance: AccessLevel,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
    ) -> RetrievalResult: ...


class RetrievalAgent:
    def __init__(self, retriever: Retriever, top_k: int, *, screen: bool = True) -> None:
        self.retriever = retriever
        self.top_k = top_k
        self.screen = screen  # quarantine passages that address the model (ADR 009)

    async def __call__(self, state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
        step = state.get("active_step")
        if step is None or not step.searches:
            return {}
        principal = runtime.context.principal
        if not principal.can(Permission.KNOWLEDGE_SEARCH):  # enforced again at execution time
            raise AuthorizationError(f"role {principal.role} may not search the knowledge base")
        step_no = state.get("step_count", 0)
        emit(
            ActivityKind.RETRIEVAL,
            NODE,
            f"Searching the knowledge base ({len(step.searches)} queries)",
            "started",
            queries=[t.query for t in step.searches],
            clearance=principal.clearance.value,
        )
        outcomes = await asyncio.gather(
            *(self._search(t, principal.clearance) for t in step.searches),
            return_exceptions=True,
        )

        evidence: list[Evidence] = []
        logs: list[RetrievalLog] = []
        errors: list[AgentError] = []
        for task, outcome in zip(step.searches, outcomes, strict=True):
            log_entry = RetrievalLog(
                step=step_no,
                query=task.query,
                filters=task.filters.to_pinecone() if task.filters else None,
            )
            if isinstance(outcome, BaseException):
                if not isinstance(outcome, Exception):
                    raise outcome  # cancellation must propagate
                error = agent_error(outcome, NODE)
                errors.append(error)
                log_entry.error = error.message
            else:
                result, ms = outcome
                evidence.extend(result.hits)
                log_entry.hits = len(result.hits)
                log_entry.top_docs = list(dict.fromkeys(h.doc_id for h in result.hits))[:5]
                reranks = [h.scores.rerank for h in result.hits if h.scores.rerank is not None]
                log_entry.best_rerank = max(reranks) if reranks else None
                log_entry.degraded = result.diagnostics.degraded
                log_entry.duration_ms = ms
            logs.append(log_entry)
            emit(
                ActivityKind.RETRIEVAL,
                NODE,
                f'"{task.query}": '
                + (f"failed ({log_entry.error})" if log_entry.error else f"{log_entry.hits} hits"),
                "failed" if log_entry.error else "info",
                **log_entry.model_dump(exclude={"step", "query"}),
            )

        held: list[Quarantined] = []
        if self.screen:
            evidence, held = screen_evidence(evidence)
            report_quarantine(NODE, held)
        unique_docs = len({e.doc_id for e in evidence})
        emit(
            ActivityKind.RETRIEVAL,
            NODE,
            f"Found {len(evidence)} passages from {unique_docs} documents",
            "failed" if errors and not evidence else "completed",
        )
        return {"evidence": evidence, "retrievals": logs, "errors": errors, "quarantined": held}

    async def _search(
        self, task: SearchTask, clearance: AccessLevel
    ) -> tuple[RetrievalResult, float]:
        started = time.perf_counter()
        result = await self.retriever.search(
            task.query, clearance=clearance, filters=task.filters, top_k=self.top_k
        )
        return result, round((time.perf_counter() - started) * 1000, 1)
