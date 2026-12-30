"""Supervisor: plan once with the LLM, execute the plan in code, re-plan only when needed.

A naive supervisor calls the LLM after every agent step ("what next?"). That doubles latency and
free-tier quota for the common case where the first plan was fine. Instead (plan-and-execute):

1. First visit of a turn: one ``router``-slot call returns intent, searches and an optional
   ``tool_task`` for the tool agent (the plan). The planner only hears about the tools the
   user's role may use, so it cannot plan a step the user is not allowed to run.
2. Each later visit: deterministic code dispatches the next step.
3. Only if the evidence turns out weak does it call the LLM again, with feedback about what was
   searched and found, bounded by ``max_replans``.
4. ``max_steps`` caps agent dispatches per turn, whatever the LLM says.

If the planner LLM fails, the supervisor degrades instead of failing the turn: it searches with
the user's own words.
"""

from __future__ import annotations

import datetime as dt
from typing import Literal

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import BaseModel, Field, ValidationError

from bank_assistant.auth.principal import Permission
from bank_assistant.config import GraphSettings
from bank_assistant.graph.context import AgentContext
from bank_assistant.graph.events import ActivityKind, emit
from bank_assistant.graph.prompts import (
    REPLAN_FEEDBACK,
    render_transcript,
    render_user_notes,
    supervisor_system,
)
from bank_assistant.graph.state import AgentError, AgentState, PlanStep, SearchTask, agent_error
from bank_assistant.knowledge.models import Department, DocumentType
from bank_assistant.llm import ModelHandle
from bank_assistant.logging_setup import get_logger
from bank_assistant.resilience import deadline
from bank_assistant.retrieval.filters import FilterableAttribute, SearchFilters
from bank_assistant.tools.executor import ToolExecutor
from bank_assistant.tools.models import ToolSpec

log = get_logger(__name__)
NODE = "supervisor"
Next = Literal["retrieval_agent", "research_agent", "tool_agent", "response_agent"]
AGENT_NODES: dict[str, Next] = {
    "retrieval": "retrieval_agent",
    "research": "research_agent",
    "tools": "tool_agent",
}
Intent = Literal["knowledge", "follow_up", "greeting", "out_of_scope"]


# --- what the planner LLM returns ----------------------------------------------------------------
# Deliberately flat and lenient (plain strings): small models fill simple schemas reliably.
# Values are validated and normalised in code, and an invalid filter is dropped, not trusted.


class PlannedFilters(BaseModel):
    departments: list[str] = Field(default_factory=list)
    document_types: list[str] = Field(default_factory=list)
    date_from: str | None = Field(default=None, description="YYYY-MM-DD")
    date_to: str | None = Field(default=None, description="YYYY-MM-DD")
    root_cause_category: list[str] = Field(default_factory=list)
    service: list[str] = Field(default_factory=list)
    severity: list[str] = Field(default_factory=list)


class PlannedSearch(BaseModel):
    query: str = Field(description="standalone search query")
    filters: PlannedFilters | None = None


class SupervisorDecision(BaseModel):
    intent: Intent
    rationale: str = Field(description="one short sentence explaining the plan")
    searches: list[PlannedSearch] = Field(default_factory=list)
    research_task: str | None = Field(
        default=None, description="a broad question spanning many documents, or null"
    )
    tool_task: str | None = Field(
        default=None, description="instruction for the enterprise tools, or null"
    )


def to_search_filters(planned: PlannedFilters | None) -> tuple[SearchFilters | None, list[str]]:
    """Validate LLM-proposed filters. Returns the usable filters and what was dropped."""
    if planned is None:
        return None, []
    dropped: list[str] = []

    def keep(values: list[str], allowed: set[str], label: str) -> list[str]:
        out = []
        for v in values:
            norm = v.strip().lower().replace(" ", "_")
            if label == "service":
                norm = norm.replace("_", "-")
            elif label == "severity":
                norm = norm.upper()
            if norm in allowed:
                out.append(norm)
            else:
                dropped.append(f"{label}={v}")
        return out

    def day(value: str | None, label: str) -> dt.date | None:
        if not value:
            return None
        try:
            return dt.date.fromisoformat(value.strip())
        except ValueError:
            dropped.append(f"{label}={value}")
            return None

    attributes: dict[FilterableAttribute, list[str]] = {}
    for attr, values, allowed in (
        ("root_cause_category", planned.root_cause_category, _ROOT_CAUSES),
        ("service", planned.service, _SERVICES),
        ("severity", planned.severity, {"SEV1", "SEV2", "SEV3"}),
    ):
        kept = keep(values, allowed, attr)
        if kept:
            attributes[attr] = kept  # type: ignore[index]
    try:
        filters = SearchFilters(
            departments=[Department(d) for d in keep(planned.departments, _DEPTS, "department")],
            document_types=[
                DocumentType(t) for t in keep(planned.document_types, _TYPES, "document_type")
            ],
            date_from=day(planned.date_from, "date_from"),
            date_to=day(planned.date_to, "date_to"),
            attributes=attributes,
        )
    except ValidationError as exc:
        return None, [*dropped, f"filters rejected: {exc.errors()[0]['msg']}"]
    return (None if filters.is_empty() else filters), dropped


_DEPTS = {d.value for d in Department}
_TYPES = {t.value for t in DocumentType}
_ROOT_CAUSES = {
    "connection_pool_exhaustion",
    "tls_certificate_expiry",
    "third_party_timeout",
    "configuration_error",
    "dns_misconfiguration",
    "key_rotation",
    "cdn_misconfiguration",
}
_SERVICES = {
    "payment-gateway",
    "instant-payments-hub",
    "card-auth-service",
    "identity-service",
    "internet-banking-web",
}


def latest_question(messages: list[AnyMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return m.text
    return ""


class Supervisor:
    def __init__(
        self,
        planner: ModelHandle,
        settings: GraphSettings,
        bank_name: str,
        tools: ToolExecutor | None = None,
        research: bool = False,
    ) -> None:
        self._planner = planner.structured(SupervisorDecision)
        self.settings = settings
        self.bank_name = bank_name
        self.tools = tools
        self.research = research

    async def __call__(self, state: AgentState, runtime: Runtime[AgentContext]) -> Command[Next]:
        ctx = runtime.context
        update: AgentState = {}
        plan = list(state.get("plan", []))

        if state.get("intent") is None:  # first visit this turn: make the plan
            emit(ActivityKind.ROUTING, NODE, "Planning how to answer", "started")
            catalog = await self.tools.catalog(ctx.principal) if self.tools else []
            decision, errors = await self._decide(state, ctx, feedback=None, tools=catalog)
            plan = self._to_plan(decision, ctx, tools_allowed=bool(catalog), first=True)
            update = {"intent": decision.intent, "errors": errors}
            self._announce(decision, plan)
            if decision.intent == "follow_up" and (previous := state.get("previous_evidence")):
                update["evidence"] = previous  # merged with anything new searches find
                emit(
                    ActivityKind.MEMORY,
                    NODE,
                    f"Reusing {len(previous)} passages from the previous answer",
                    passages=len(previous),
                )
        elif (
            not plan
            and self._needs_replan(state)
            and deadline.has_time(self.settings.min_step_s * 2, self.settings.answer_reserve_s)
        ):
            emit(ActivityKind.ROUTING, NODE, "Evidence is weak, re-planning", "started")
            decision, errors = await self._decide(state, ctx, feedback=self._feedback(state))
            # A re-plan is about weak *search* results: tool steps already ran and are not
            # repeated (an action could otherwise be requested twice).
            plan = self._to_plan(decision, ctx, tools_allowed=False, first=False)
            update = {"replans": state.get("replans", 0) + 1, "errors": errors}
            self._announce(decision, plan)

        steps = state.get("step_count", 0)
        if plan and steps >= self.settings.max_steps:
            emit(ActivityKind.ROUTING, NODE, "Step budget reached, answering with what we have")
            plan = []
        if plan and not deadline.has_time(self.settings.min_step_s, self.settings.answer_reserve_s):
            # Better a partial answer now than a complete one the turn timeout throws away.
            skipped = len(plan)
            emit(
                ActivityKind.RESILIENCE,
                NODE,
                f"Time budget nearly used: skipping {skipped} step(s), answering now",
                "failed",
                skipped=skipped,
            )
            update["errors"] = [
                *update.get("errors", []),
                AgentError(
                    node=NODE,
                    code="turn_budget_exhausted",
                    message=f"{skipped} planned step(s) skipped to answer in time",
                    retryable=False,
                ),
            ]
            plan = []
        if plan:
            step, *rest = plan
            label = {"tools": "tool"}.get(step.agent, step.agent)
            emit(ActivityKind.ROUTING, NODE, f"Routing to the {label} agent", "completed")
            return Command(
                goto=AGENT_NODES[step.agent],
                update={**update, "plan": rest, "active_step": step, "step_count": steps + 1},
            )
        emit(ActivityKind.ROUTING, NODE, "Routing to the response agent", "completed")
        return Command(goto="response_agent", update={**update, "plan": [], "active_step": None})

    # --- planning -----------------------------------------------------------------------------

    async def _decide(
        self,
        state: AgentState,
        ctx: AgentContext,
        feedback: str | None,
        tools: list[ToolSpec] | None = None,
    ) -> tuple[SupervisorDecision, list[AgentError]]:
        messages = state.get("messages", [])
        question = latest_question(messages)
        history = messages[-(self.settings.history_messages + 1) : -1]
        p = ctx.principal
        prompt: list[AnyMessage] = [
            SystemMessage(
                supervisor_system(
                    bank=self.bank_name,
                    today=ctx.today.isoformat(),
                    user=p.name,
                    role=p.role.value,
                    department=p.department.value if p.department else None,
                    max_searches=self.settings.max_searches_per_step,
                    tools=tools or [],
                    research=self.research and ctx.principal.can(Permission.KNOWLEDGE_SEARCH),
                )
            ),
            HumanMessage(
                f"{render_user_notes(state.get('memories', []))}"
                f"Conversation so far:\n{render_transcript(history, state.get('summary', ''))}"
                f"\n\nLATEST user message:\n{question}" + (f"\n\n{feedback}" if feedback else "")
            ),
        ]
        try:
            return await self._planner.ainvoke(prompt), []
        except Exception as exc:  # LLM down, quota, unparseable output, ...
            error = agent_error(exc, NODE)
            log.warning("planner_failed", error=error.message, replan=feedback is not None)
            emit(ActivityKind.ERROR, NODE, "Planner unavailable, using a direct search", "failed")
            if feedback is not None:  # a failed re-plan just means: answer with what we have
                fallback = SupervisorDecision(intent="knowledge", rationale="re-plan failed")
            else:
                fallback = SupervisorDecision(
                    intent="knowledge",
                    rationale="planner unavailable; searching with the user's own words",
                    searches=[PlannedSearch(query=question)] if question else [],
                )
            return fallback, [error]

    def _to_plan(
        self, decision: SupervisorDecision, ctx: AgentContext, *, tools_allowed: bool, first: bool
    ) -> list[PlanStep]:
        plan: list[PlanStep] = []
        question = (decision.research_task or "").strip()
        researching = (
            first
            and bool(question)
            and self.research
            and decision.intent in ("knowledge", "follow_up")
            and ctx.principal.can(Permission.KNOWLEDGE_SEARCH)
        )
        if researching:
            # Research does its own exploring and searching: planned searches would only
            # repeat part of it, so they are dropped.
            plan.append(PlanStep(agent="research", task=question[:1000]))
        else:
            plan.extend(self._search_plan(decision, ctx))
        task = (decision.tool_task or "").strip()
        if task and decision.intent in ("knowledge", "follow_up"):
            if tools_allowed:
                plan.append(PlanStep(agent="tools", task=task[:1000]))
            else:
                emit(ActivityKind.ROUTING, NODE, "Tool step skipped: no tools for this request")
        return plan

    def _search_plan(self, decision: SupervisorDecision, ctx: AgentContext) -> list[PlanStep]:
        if not decision.searches:
            return []
        if not ctx.principal.can(Permission.KNOWLEDGE_SEARCH):
            emit(ActivityKind.ROUTING, NODE, "Knowledge search is not permitted for this role")
            return []
        tasks: list[SearchTask] = []
        for planned in decision.searches[: self.settings.max_searches_per_step]:
            query = planned.query.strip()
            if not query:
                continue
            filters, dropped = to_search_filters(planned.filters)
            if dropped:
                emit(ActivityKind.ROUTING, NODE, "Ignored invalid filters", dropped=dropped)
            tasks.append(SearchTask(query=query[:500], filters=filters))
        # A filter may focus the results but must never hide the answer: planners filter on the
        # event a question mentions ("the May 2025 outage"), which excludes the policy that
        # answers it. So every filtered search also runs without its filters; the reranker then
        # orders both sets together.
        open_queries = {t.query for t in tasks if t.filters is None}
        for query in dict.fromkeys(t.query for t in tasks if t.filters is not None):
            if query not in open_queries:
                tasks.append(SearchTask(query=query))
        return [PlanStep(agent="retrieval", searches=tasks)] if tasks else []

    def _announce(self, decision: SupervisorDecision, plan: list[PlanStep]) -> None:
        emit(
            ActivityKind.ROUTING,
            NODE,
            f"Intent: {decision.intent}. {decision.rationale}",
            "completed",
            intent=decision.intent,
            searches=[
                {
                    "query": t.query,
                    "filters": t.filters.to_pinecone() if t.filters else None,
                }
                for step in plan
                for t in step.searches
            ],
            research_task=next((s.task for s in plan if s.agent == "research"), None),
            tool_task=next((s.task for s in plan if s.agent == "tools"), None),
        )

    # --- re-planning --------------------------------------------------------------------------

    def _needs_replan(self, state: AgentState) -> bool:
        if state.get("replans", 0) >= self.settings.max_replans:
            return False
        if state.get("intent") not in ("knowledge", "follow_up"):
            return False
        if state.get("research") is not None:
            return False  # research explored broadly already; its own limits apply
        logs = state.get("retrievals", [])
        if not logs or all(r.error and r.hits == 0 for r in logs):
            return False  # nothing ran, or search itself is down: re-planning will not help
        evidence = state.get("evidence", [])
        if not evidence:
            return True
        best = max((e.scores.rerank for e in evidence if e.scores.rerank is not None), default=None)
        return best is not None and best < self.settings.min_rerank_score

    def _feedback(self, state: AgentState) -> str:
        lines = []
        for r in state.get("retrievals", []):
            found = ", ".join(r.top_docs) if r.top_docs else "nothing"
            score = f", best relevance {r.best_rerank:.2f}" if r.best_rerank is not None else ""
            lines.append(f'- "{r.query}" (filters: {r.filters or "none"}) -> {found}{score}')
        return REPLAN_FEEDBACK.format(log="\n".join(lines))
