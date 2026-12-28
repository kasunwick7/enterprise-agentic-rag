"""The research subgraph (ADR 006).

    START ─┬─(fresh question)──▶ plan ──▶ explore ──▶ dispatch ═╦═▶ analyze (xN) ──┐
           │                                                    ║                ├──▶ reduce ──▶ END
           └─(delegated slice)─────────────────────▶ dispatch ═╩═▶ delegate (xM) ─┘
                                                                     │
                                                       the same subgraph, depth + 1

- **plan**: the ``worker`` model writes an exploration program (one repair attempt if it fails).
- **explore**: the program runs against the permission-bound workspace and selects sections.
- **dispatch**: packs the sections into batches of ``batch_chars``. Up to ``max_batches``
  batches are analysed directly (``Send`` to ``analyze``, run in parallel). More than that,
  and the sections are split into groups that each go to ``delegate``, which runs this whole
  graph again one level deeper on its group. Below ``max_depth`` nothing is delegated: the
  first batches are analysed and the rest are reported as dropped.
- **reduce**: merges the findings (and computed notes) into one report.

Two shared limits bound the cost of a run, whatever the model writes: ``max_llm_calls`` across
all levels (a ``Budget`` in a context variable, shared by every task of the run) and
``max_parallel`` concurrent sub-calls (a semaphore, for provider rate limits).

Every node degrades instead of failing: a broken program falls back to a plain search, a
failed batch is recorded and skipped, a failed reduce returns the findings unmerged.
"""

from __future__ import annotations

import asyncio
import contextvars
import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send
from pydantic import BaseModel, Field

from bank_assistant.config import ResearchSettings
from bank_assistant.errors import AppError
from bank_assistant.graph.context import AgentContext
from bank_assistant.graph.events import ActivityKind, emit
from bank_assistant.guardrails.screening import report_quarantine
from bank_assistant.knowledge.document_store import StoredDocument
from bank_assistant.llm import ModelHandle
from bank_assistant.logging_setup import get_logger
from bank_assistant.research import prompts
from bank_assistant.research.interpreter import run_program
from bank_assistant.research.models import Finding, ResearchReport, Section
from bank_assistant.research.workspace import Workspace

log = get_logger(__name__)
NODE = "research_agent"

DocumentsLoader = Callable[[], Any]  # async () -> list[StoredDocument]
SearchFactory = Callable[[AgentContext], Callable[[str, int], list[tuple[str, str, float]]] | None]


# --- budget shared by every task of one research run -----------------------------------------


class Budget:
    def __init__(self, limit: int) -> None:
        self.limit, self.used = limit, 0

    def take(self) -> bool:
        if self.used >= self.limit:
            return False
        self.used += 1
        return True


_BUDGET: contextvars.ContextVar[Budget | None] = contextvars.ContextVar(
    "research_budget", default=None
)


def current_budget() -> Budget:
    budget = _BUDGET.get()
    if budget is None:  # used outside ResearchAgent (tests of the subgraph alone)
        budget = Budget(10_000)
        _BUDGET.set(budget)
    return budget


def start_budget(limit: int) -> contextvars.Token[Budget | None]:
    return _BUDGET.set(Budget(limit))


def reset_budget(token: contextvars.Token[Budget | None]) -> None:
    _BUDGET.reset(token)


# --- LLM output shapes ------------------------------------------------------------------------


class ResearchPlan(BaseModel):
    rationale: str = ""
    code: str


class BatchFindings(BaseModel):
    findings: list[Finding] = Field(default_factory=list)


class Reduced(BaseModel):
    summary: str = ""
    findings: list[Finding] = Field(default_factory=list)


# --- state ------------------------------------------------------------------------------------


def _deepest(a: int, b: int) -> int:
    return max(a, b)


class ResearchState(TypedDict, total=False):
    question: str
    depth: int
    scope: list[Section]  # set when a parent level delegated these sections
    code: str
    notes: list[str]
    sections: list[Section]  # this level's working set
    batch: list[Section]  # Send payload for analyze
    batch_no: int
    batch_count: int
    plan: list[list[Section]]  # dispatch's decision: batches, or groups to delegate
    delegated: bool
    findings: Annotated[list[Finding], operator.add]
    found_sections: Annotated[list[Section], operator.add]  # sections deeper levels cited
    degraded: Annotated[list[str], operator.add]
    depth_reached: Annotated[int, _deepest]
    report: ResearchReport


def pack(sections: Sequence[Section], capacity: int) -> list[list[Section]]:
    """Split in order into the fewest batches of at most ``capacity`` characters, balanced:
    with 4,100 characters and a 4,000 capacity that is two batches of ~2,050, not 4,000 + 100.
    (A single section larger than the capacity gets a batch of its own.)"""
    total = sum(s.size for s in sections)
    if not sections:
        return []
    count = -(-total // capacity)  # ceiling division
    target = max(-(-total // count), 1)
    batches: list[list[Section]] = []
    current: list[Section] = []
    size = 0
    for s in sections:
        if current and (size + s.size > capacity or size >= target):
            batches.append(current)
            current, size = [], 0
        current.append(s)
        size += s.size
    if current:
        batches.append(current)
    return batches


FALLBACK_PROGRAM = """\
for hit in search(QUESTION, 10):
    collect(hit["doc_id"], hit["section"])
"""


@dataclass
class ResearchDeps:
    settings: ResearchSettings
    worker: ModelHandle
    load_documents: DocumentsLoader
    search_for: SearchFactory  # builds the blocking search bound to the caller's clearance
    bank_name: str


class ResearchGraph:
    def __init__(self, deps: ResearchDeps) -> None:
        self.deps = deps
        self.s = deps.settings
        self._plan = deps.worker.structured(ResearchPlan)
        self._analyze = deps.worker.structured(BatchFindings)
        self._reduce = deps.worker.structured(Reduced)
        self._slots = asyncio.Semaphore(self.s.max_parallel)
        self.graph: CompiledStateGraph[Any, AgentContext, Any, Any] = self._build()

    # --- graph ------------------------------------------------------------------------------

    def _build(self) -> CompiledStateGraph[Any, AgentContext, Any, Any]:
        g = StateGraph(ResearchState, context_schema=AgentContext)
        g.add_node("plan", self.plan)
        g.add_node("explore", self.explore)
        g.add_node("dispatch", self.dispatch)
        g.add_node("analyze", self.analyze)
        g.add_node("delegate", self.delegate)
        g.add_node("reduce", self.reduce)
        g.add_conditional_edges(START, self._entry, ["plan", "dispatch"])
        g.add_edge("plan", "explore")
        g.add_edge("explore", "dispatch")
        g.add_conditional_edges("dispatch", self._fan_out, ["analyze", "delegate", "reduce"])
        g.add_edge("analyze", "reduce")
        g.add_edge("delegate", "reduce")
        g.add_edge("reduce", END)
        # No checkpointer of its own: inside the main graph it inherits the parent's.
        return g.compile(name="research")

    @staticmethod
    def _entry(state: ResearchState) -> str:
        return "dispatch" if state.get("scope") else "plan"

    def _fan_out(self, state: ResearchState) -> list[Send] | str:
        plan = state.get("plan") or []
        if not plan:
            return "reduce"
        question, depth = state["question"], state.get("depth", 0)
        if state.get("delegated"):
            return [
                Send("delegate", {"question": question, "depth": depth, "scope": group})
                for group in plan
            ]
        return [
            Send(
                "analyze",
                {
                    "question": question,
                    "depth": depth,
                    "batch": batch,
                    "batch_no": i,
                    "batch_count": len(plan),
                },
            )
            for i, batch in enumerate(plan, start=1)
        ]

    # --- nodes ------------------------------------------------------------------------------

    async def _llm(self, runnable: Any, messages: list[Any]) -> Any | None:
        """One budgeted, rate-limited LLM call; None when the budget is spent."""
        if not current_budget().take():
            return None
        async with self._slots:
            return await runnable.ainvoke(messages)

    async def _plan_system(self, ctx: AgentContext) -> str:
        documents = await self.deps.load_documents()
        visible = [d for d in documents if ctx.principal.clearance.allows(d.metadata.access_level)]
        return prompts.plan_system(
            bank=self.deps.bank_name,
            today=ctx.today.isoformat(),
            max_search=self.s.max_search_calls,
            max_sections=self.s.max_sections,
            overview=prompts.corpus_overview(visible),
        )

    async def plan(self, state: ResearchState, runtime: Runtime[AgentContext]) -> ResearchState:
        ctx = runtime.context
        emit(ActivityKind.RESEARCH, NODE, "Writing an exploration program", "started", depth=0)
        messages = [
            SystemMessage(await self._plan_system(ctx)),
            HumanMessage(prompts.PLAN_USER.format(question=state["question"])),
        ]
        try:
            plan = await self._llm(self._plan, messages)
        except Exception as exc:
            log.warning("research_plan_failed", error=str(exc)[:200])
            plan = None
        if plan is None or not plan.code.strip():
            return {"code": "", "degraded": ["the research planner was unavailable"]}
        emit(
            ActivityKind.RESEARCH,
            NODE,
            f"Program written: {plan.rationale}".strip(),
            "completed",
            code=plan.code,
            lines=len(plan.code.splitlines()),
        )
        return {"code": plan.code}

    async def explore(self, state: ResearchState, runtime: Runtime[AgentContext]) -> ResearchState:
        ctx = runtime.context
        documents: list[StoredDocument] = await self.deps.load_documents()
        fallback = FALLBACK_PROGRAM.replace("QUESTION", repr(state["question"]))
        program = state.get("code", "") or fallback
        degraded: list[str] = []
        # The planned program; if it fails, one repaired version; then a plain search.
        for attempt in range(3):
            workspace = self._workspace(documents, ctx)
            try:
                result = await run_program(
                    program, workspace.api(), timeout_s=self.s.program_timeout_s
                )
                error = result.error
            except AppError as exc:  # refused by the checker, or timed out
                error = exc.detail
            if error is None and workspace.sections():
                break
            error = error or "the program selected no sections"
            emit(ActivityKind.RESEARCH, NODE, f"Program failed: {error}", "failed", error=error)
            if program == fallback:
                break  # nothing left to try
            repaired = await self._repair(state, ctx, program, error) if attempt == 0 else ""
            if repaired:
                program = repaired
            else:
                program = fallback
                degraded.append("the exploration program failed; a plain search was used")
        sections = workspace.sections()
        if workspace.dropped:
            degraded.append(f"{workspace.dropped} further sections were not read (section limit)")
        report_quarantine(NODE, workspace.quarantined)
        docs = sorted({s.doc_id for s in sections})
        emit(
            ActivityKind.RESEARCH,
            NODE,
            f"Exploration selected {len(sections)} sections from {len(docs)} documents",
            "completed",
            sections=len(sections),
            documents=docs,
            notes=workspace.notes,
            searches=workspace.search_calls,
        )
        return {
            "code": program,
            "sections": sections,
            "notes": workspace.notes,
            "degraded": degraded,
            "depth_reached": 0,
        }

    async def _repair(self, state: ResearchState, ctx: AgentContext, code: str, error: str) -> str:
        messages = [
            SystemMessage(await self._plan_system(ctx)),
            HumanMessage(prompts.PLAN_USER.format(question=state["question"])),
            HumanMessage(prompts.PLAN_REPAIR.format(code=code, error=error)),
        ]
        try:
            fixed = await self._llm(self._plan, messages)
        except Exception:
            return ""
        if fixed is not None:
            emit(ActivityKind.RESEARCH, NODE, "Program repaired", "info", code=fixed.code)
        return fixed.code if fixed is not None else ""

    def _workspace(self, documents: list[StoredDocument], ctx: AgentContext) -> Workspace:
        return Workspace(
            documents,
            clearance=ctx.principal.clearance,
            max_sections=self.s.max_sections,
            max_search_calls=self.s.max_search_calls,
            search=self.deps.search_for(ctx),
        )

    def dispatch(self, state: ResearchState) -> ResearchState:
        depth = state.get("depth", 0)
        sections = state.get("scope") or state.get("sections") or []
        batches = pack(sections, self.s.batch_chars)
        if len(batches) <= self.s.max_batches:
            plan, delegated = batches, False
        elif depth < self.s.max_depth:
            # Too much for one level: split *everything* into at most max_batches groups, each
            # researched one level deeper (where it is split again if still too large). Only
            # at max_depth is material dropped, so capacity is batch_chars * max_batches **
            # (max_depth + 1): 4,000 x 3^3 = 108,000 characters with the defaults.
            share = -(-sum(x.size for x in sections) // self.s.max_batches)
            groups = pack(sections, max(share, self.s.batch_chars))
            head, tail = groups[: self.s.max_batches - 1], groups[self.s.max_batches - 1 :]
            plan = [*head, [x for g in tail for x in g]] if tail else head
            delegated = True
        else:
            plan, delegated = batches[: self.s.max_batches], False
        kept = sum(len(p) for p in plan)
        degraded = []
        if kept < len(sections):
            degraded.append(f"{len(sections) - kept} sections were not analysed (depth limit)")
        if plan:
            what = (
                f"Delegating {len(plan)} groups to depth {depth + 1}"
                if delegated
                else f"Analysing {kept} sections in {len(plan)} parallel batches"
            )
            emit(
                ActivityKind.RESEARCH,
                NODE,
                f"{what} (depth {depth})",
                "info",
                depth=depth,
                batches=len(plan),
                delegated=delegated,
            )
        return {
            "plan": plan,
            "delegated": delegated,
            "sections": sections,
            "degraded": degraded,
            "depth_reached": depth,
        }

    async def analyze(self, state: ResearchState) -> ResearchState:
        batch, depth = state["batch"], state.get("depth", 0)
        label = f"Batch {state.get('batch_no', 1)}/{state.get('batch_count', 1)} (depth {depth})"
        messages = [
            SystemMessage(prompts.ANALYZE_SYSTEM.format(bank=self.deps.bank_name)),
            HumanMessage(
                prompts.ANALYZE_USER.format(
                    question=state["question"], sections=prompts.render_sections(batch)
                )
            ),
        ]
        try:
            result = await self._llm(self._analyze, messages)
        except Exception as exc:
            log.warning("research_batch_failed", error=str(exc)[:200])
            emit(ActivityKind.RESEARCH, NODE, f"{label} failed", "failed")
            return {"degraded": [f"one batch of {len(batch)} sections could not be analysed"]}
        if result is None:
            return {"degraded": ["the research call budget ran out before every batch"]}
        known = {s.id for s in batch}
        findings = _valid(result.findings, known)
        emit(
            ActivityKind.RESEARCH,
            NODE,
            f"{label}: {len(findings)} findings from {len(batch)} sections",
            "completed",
            depth=depth,
            findings=len(findings),
        )
        return {"findings": findings}

    async def delegate(self, state: ResearchState, runtime: Runtime[AgentContext]) -> ResearchState:
        """Recursion: the same research graph, on a slice, one level deeper."""
        child = await self.graph.ainvoke(
            {
                "question": state["question"],
                "depth": state.get("depth", 0) + 1,
                "scope": state["scope"],
            },
            context=runtime.context,
        )
        report: ResearchReport = child["report"]
        return {
            "findings": report.findings,
            "found_sections": report.sections,
            "degraded": report.degraded,
            "depth_reached": report.depth_reached,
        }

    async def reduce(self, state: ResearchState) -> ResearchState:
        question, depth = state["question"], state.get("depth", 0)
        findings = list(state.get("findings", []))
        notes = list(state.get("notes", []))
        degraded = list(dict.fromkeys(state.get("degraded", [])))
        sections = {s.id: s for s in [*state.get("sections", []), *state.get("found_sections", [])]}
        summary = ""
        # One batch already gave precise findings; only merge when there is something to merge.
        if len(findings) > 1 and (len(findings) > 6 or state.get("delegated") or depth == 0):
            messages = [
                SystemMessage(prompts.REDUCE_SYSTEM.format(bank=self.deps.bank_name)),
                HumanMessage(
                    prompts.REDUCE_USER.format(
                        question=question,
                        notes="\n".join(f"- {n}" for n in notes) or "(none)",
                        findings=prompts.render_findings(findings),
                    )
                ),
            ]
            try:
                reduced = await self._llm(self._reduce, messages)
            except Exception as exc:
                log.warning("research_reduce_failed", error=str(exc)[:200])
                reduced = None
                degraded.append("findings could not be merged; they are listed as found")
            if reduced is not None:
                merged = _valid(reduced.findings, set(sections))
                if merged:
                    findings, summary = merged, reduced.summary
        cited = list(dict.fromkeys(e for f in findings for e in f.evidence))
        if not findings and sections and depth == 0:
            # Every batch came back empty (or failed): rather than lose the exploration, hand
            # the selected sections to the answer as plain evidence.
            cited = list(sections)
            degraded.append("no findings were extracted; the selected sections were used directly")
        report = ResearchReport(
            question=question,
            summary=summary,
            findings=findings,
            notes=notes,
            sections=[sections[i] for i in cited if i in sections],
            code=state.get("code", ""),
            depth_reached=max(state.get("depth_reached", 0), depth),
            llm_calls=current_budget().used,
            degraded=degraded,
        )
        if depth == 0:
            emit(
                ActivityKind.RESEARCH,
                NODE,
                f"Report: {len(findings)} findings citing {len(report.sections)} sections "
                f"(depth reached {report.depth_reached}, {report.llm_calls} LLM calls)",
                "completed",
                findings=len(findings),
                sections=len(report.sections),
                depth_reached=report.depth_reached,
                llm_calls=report.llm_calls,
            )
        return {"report": report}


def _valid(findings: Sequence[Finding], known: set[str]) -> list[Finding]:
    """Keep findings whose evidence ids exist; a claim without support is dropped."""
    out = []
    for f in findings:
        evidence = [e for e in dict.fromkeys(e.strip() for e in f.evidence) if e in known]
        if f.claim.strip() and evidence:
            out.append(Finding(claim=f.claim.strip()[:600], evidence=evidence))
    return out
