"""Graph state: what agents share, and the rules for combining their writes.

LangGraph merges each node's returned dict into the state. A **reducer** decides how a key is
merged; without one the new value replaces the old. We pick a reducer per key on purpose:

- ``messages``: ``add_messages`` appends, replaces by id, and deletes on ``RemoveMessage``
  (used by summarisation).
- ``evidence``: dedupe by chunk id, keep the better-scored copy, keep it ranked.
- ``retrievals``, ``tool_results``, ``errors``: append-only logs. A node can add to them but
  cannot erase another agent's record, which limits how far one bad agent can corrupt shared state.

State persists across turns (checkpointer), so per-turn keys are reset by ``begin_turn`` with
``Overwrite``, which bypasses the reducer.

Identity is *not* here: it lives in the runtime context (see ``context.py``).
"""

from __future__ import annotations

import datetime as dt
import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field

from bank_assistant.errors import AppError
from bank_assistant.guardrails.models import InputCheck, OutputCheck, Quarantined
from bank_assistant.memory.models import Memory
from bank_assistant.research.models import Finding, ResearchReport, Section
from bank_assistant.retrieval.filters import SearchFilters
from bank_assistant.retrieval.hybrid import Evidence
from bank_assistant.tools.models import PendingAction, ToolResult

AgentName = Literal["retrieval", "research", "tools"]


class SearchTask(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str
    filters: SearchFilters | None = None


class PlanStep(BaseModel):
    model_config = ConfigDict(frozen=True)

    agent: AgentName
    searches: list[SearchTask] = Field(default_factory=list)
    task: str | None = None  # for the tool and research agents: what to find out or do


class RetrievalLog(BaseModel):
    """One executed search, summarised for the supervisor, the activity panel and traces."""

    step: int
    query: str
    filters: dict[str, object] | None = None
    hits: int = 0
    top_docs: list[str] = Field(default_factory=list)
    best_rerank: float | None = None
    degraded: list[str] = Field(default_factory=list)
    error: str | None = None
    duration_ms: float = 0.0


class AgentError(BaseModel):
    node: str
    code: str
    message: str
    retryable: bool = False
    at: str = Field(default_factory=lambda: dt.datetime.now(dt.UTC).isoformat())


class Citation(BaseModel):
    marker: int  # the [n] used in the answer
    chunk_id: str
    doc_id: str
    title: str
    section: str
    pages: str
    access_level: str


class ToolCitation(BaseModel):
    marker: str  # the [T1] used in the answer
    tool: str
    title: str
    ok: bool


class AnswerInfo(BaseModel):
    citations: list[Citation] = Field(default_factory=list)
    tool_citations: list[ToolCitation] = Field(default_factory=list)
    unknown_markers: list[str] = Field(default_factory=list)  # cited [n]/[Tn] that don't exist
    degraded: bool = False
    notes: list[str] = Field(default_factory=list)  # e.g. "search was partially unavailable"
    validation: OutputCheck | None = None  # the output guard's verdict


def agent_error(exc: BaseException, node: str) -> AgentError:
    """Record an exception as data the supervisor and the UI can see."""
    if isinstance(exc, AppError):
        return AgentError(node=node, code=exc.code, message=exc.detail, retryable=exc.retryable)
    return AgentError(node=node, code=type(exc).__name__, message=str(exc)[:500])


def merge_evidence(left: list[Evidence] | None, right: list[Evidence] | None) -> list[Evidence]:
    best: dict[str, Evidence] = {e.chunk_id: e for e in left or []}
    for e in right or []:
        current = best.get(e.chunk_id)
        if current is None or _rank_key(e) > _rank_key(current):
            best[e.chunk_id] = e
    return sorted(best.values(), key=_rank_key, reverse=True)


def _rank_key(e: Evidence) -> tuple[float, float]:
    rerank = e.scores.rerank
    return (rerank if rerank is not None else -1.0, e.scores.fused)


class AgentState(TypedDict, total=False):
    # --- persists across turns (conversation memory) ---
    messages: Annotated[list[AnyMessage], add_messages]
    summary: str  # rolling summary of turns removed from ``messages``
    # The passages the last answer was written from. A follow-up answered "from history" is
    # grounded in these same documents, not in the model's paraphrase of them.
    previous_evidence: list[Evidence]
    # --- reset at the start of every turn ---
    turn: int
    run_id: str  # trace id of the run writing the answer; becomes the answer message's id
    memories: list[Memory]  # long-term notes about the user, recalled for this message
    intent: str | None
    plan: list[PlanStep]  # remaining steps
    active_step: PlanStep | None  # the step an agent is executing now
    step_count: int
    replans: int
    evidence: Annotated[list[Evidence], merge_evidence]
    retrievals: Annotated[list[RetrievalLog], operator.add]
    tool_results: Annotated[list[ToolResult], operator.add]
    research: ResearchReport | None  # the research agent's report, if it ran this turn
    # A write the tool agent wants to make; the approval node pauses the graph until a person
    # decides. Set by the tool agent, cleared by the approval node.
    pending_action: PendingAction | None
    errors: Annotated[list[AgentError], operator.add]
    answer: AnswerInfo | None
    # --- guardrails (ADR 009), reset every turn ---
    input_check: InputCheck | None
    quarantined: Annotated[list[Quarantined], operator.add]
    regenerations: int  # answers rewritten after a failed grounding check
    guard_feedback: str | None  # what the rewrite must fix


# Every type the checkpointer may deserialise. Loading a checkpoint revives Python objects, so
# an unrestricted deserialiser would instantiate any class named in the (possibly tampered)
# stored bytes. The checkpointer is configured to allow only these (see memory.py).
STATE_TYPES: tuple[type, ...] = (
    SearchTask,
    PlanStep,
    RetrievalLog,
    AgentError,
    Citation,
    ToolCitation,
    AnswerInfo,
    ToolResult,
    PendingAction,
    Section,
    Finding,
    ResearchReport,
    InputCheck,
    OutputCheck,
    Quarantined,
    Memory,
    Evidence,
    SearchFilters,
)
