"""Assemble the agent graph.

    START → begin_turn → input_guard ─(refused)─▶ refuse ─────────────────────┐
                             │                                                  │
                             ▼                                                  │
                       recall_memory (long-term notes about the user)           │
                             │                                                  │
                             ▼                                                  │
                         supervisor ⇄ retrieval_agent                           │
                             │   ⇅ research_agent (a recursive subgraph, ADR 006)
                             │   ⇅                                              │
                             │  tool_agent ──(write requested)──▶ approval ──▶ supervisor
                             ▼                                (pauses for a person)
                       response_agent ⇄ output_guard (rewrite once if ungrounded)
                                             └──▶ [save_memory] → [summarize_memory] → END ◀─┘

Guardrails (ADR 009) are on unless ``guardrails.enabled`` is false; without them begin_turn
goes straight to the supervisor and response_agent straight to the end.

Failure isolation ("butterfly effect"): every node has an error handler. When a node still
fails after its retries/timeout, the handler records the error as data and routes to a safe
next step, so one agent's failure changes the *quality* of the answer (and says so), not
whether the user gets one:

    supervisor crashes        → answer with whatever is in state
    retrieval_agent crashes   → back to the supervisor, which answers without evidence
    research_agent crashes    → a direct search for the same question; the answer says so
    tool_agent crashes        → back to the supervisor; the answer says data is missing
    approval crashes          → back to the supervisor; the action is recorded as failed
    input_guard crashes       → refuse: an unchecked message is not answered (fail closed)
    response_agent crashes    → deterministic fallback answer listing the sources found
    output_guard crashes      → the draft is kept, marked unverified
    time budget used up       → steps before the answer are skipped or stopped (TurnBudgetError)
                                and handled like a failure of that step, so the answer still runs
    recall_memory crashes     → the turn runs as it would for a new user
    save_memory crashes       → nothing is remembered from this turn; the answer is unaffected
    summarize_memory crashes  → turn ends normally; summarisation retries next turn
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, RetryPolicy

from bank_assistant.config import ModelSlot, Settings
from bank_assistant.graph.context import AgentContext
from bank_assistant.graph.events import ActivityKind, emit
from bank_assistant.graph.memory import Summarizer, begin_turn
from bank_assistant.graph.response_agent import ResponseAgent, fallback_answer
from bank_assistant.graph.retrieval_agent import RetrievalAgent, Retriever
from bank_assistant.graph.state import AgentState, AnswerInfo, PlanStep, SearchTask, agent_error
from bank_assistant.graph.supervisor import Supervisor
from bank_assistant.graph.tool_agent import APPROVAL_NODE, ApprovalNode, ToolAgent
from bank_assistant.guardrails.models import InputCheck, OutputCheck
from bank_assistant.guardrails.nodes import (
    INPUT_NODE,
    OUTPUT_NODE,
    REFUSE_NODE,
    InputGuard,
    OutputGuard,
    Refuse,
)
from bank_assistant.knowledge.document_store import DocumentStore
from bank_assistant.llm import LLMFactory
from bank_assistant.logging_setup import get_logger
from bank_assistant.memory.nodes import RECALL_NODE, SAVE_NODE, RecallMemory, SaveMemory
from bank_assistant.memory.store import UserMemory
from bank_assistant.research.agent import ResearchAgent
from bank_assistant.resilience import is_transient
from bank_assistant.resilience.guard import Resilience, resilient_node
from bank_assistant.tools.executor import ToolExecutor

log = get_logger(__name__)

AgentGraph = CompiledStateGraph[AgentState, AgentContext, AgentState, AgentState]


@dataclass
class GraphDeps:
    settings: Settings
    llm: LLMFactory
    retriever: Retriever
    tools: ToolExecutor | None = None
    documents: DocumentStore | None = None  # parsed corpus, for the research agent
    resilience: Resilience | None = None  # breakers and faults (ADR 010)
    memory: UserMemory | None = None  # long-term memory (ADR 007); None switches it off


def _retry_transient(exc: Exception) -> bool:
    return is_transient(exc)


# Node-level retry for transient failures. LLM clients and the retriever already retry their
# own calls; this is the outer safety net, so keep it short.
_RETRY = RetryPolicy(max_attempts=2, initial_interval=0.5, retry_on=_retry_transient)


def _failed(node: str, error: NodeError) -> dict[str, Any]:
    record = agent_error(error.error, node)
    log.error("node_failed", node=node, code=record.code, error=record.message)
    emit(ActivityKind.ERROR, node, f"{node} failed: {record.code}", "failed", code=record.code)
    return {"errors": [record]}


def build_graph(deps: GraphDeps) -> StateGraph[AgentState, AgentContext, AgentState, AgentState]:
    s = deps.settings
    g = s.graph
    researching = s.research.enabled and deps.documents is not None
    supervisor = Supervisor(
        deps.llm.for_slot(ModelSlot.ROUTER), g, s.bank_name, deps.tools, research=researching
    )
    guards = s.guardrails.enabled
    retrieval = RetrievalAgent(
        deps.retriever, s.retrieval.top_k, screen=guards and s.guardrails.screen_content
    )
    response = ResponseAgent(
        deps.llm.for_slot(ModelSlot.SYNTHESIZER), g, s.bank_name, remembers=deps.memory is not None
    )
    summarizer = Summarizer(deps.llm.for_slot(ModelSlot.WORKER), s.memory)
    saver = (
        SaveMemory(deps.llm.for_slot(ModelSlot.MEMORY), deps.memory)
        if deps.memory is not None
        else None
    )
    # Where a turn that passed the input checks starts, and where an answered one goes.
    first = RECALL_NODE if deps.memory is not None else "supervisor"
    endings = ("summarize_memory", END) + ((SAVE_NODE,) if saver is not None else ())

    def after_save(state: AgentState) -> str:
        return "summarize_memory" if summarizer.needed(state) else END

    def after_response(state: AgentState) -> str:
        return SAVE_NODE if saver is not None and saver.needed(state) else after_save(state)

    # --- error handlers: record, then route somewhere safe -------------------------------------
    def supervisor_failed(
        state: AgentState, error: NodeError
    ) -> Command[Literal["response_agent"]]:
        return Command(goto="response_agent", update=_failed("supervisor", error))

    def retrieval_failed(state: AgentState, error: NodeError) -> Command[Literal["supervisor"]]:
        return Command(goto="supervisor", update=_failed("retrieval_agent", error))

    def research_failed(state: AgentState, error: NodeError) -> Command[Literal["supervisor"]]:
        # Degrade to an ordinary search for the same question, ahead of the remaining plan.
        update = _failed("research_agent", error)
        step = state.get("active_step")
        if step is not None and step.task:
            fallback = PlanStep(agent="retrieval", searches=[SearchTask(query=step.task[:500])])
            update["plan"] = [fallback, *state.get("plan", [])]
            emit(ActivityKind.ROUTING, "research_agent", "Falling back to a direct search")
        return Command(goto="supervisor", update=update)

    def tools_failed(state: AgentState, error: NodeError) -> Command[Literal["supervisor"]]:
        return Command(goto="supervisor", update=_failed("tool_agent", error))

    def approval_failed(state: AgentState, error: NodeError) -> Command[Literal["supervisor"]]:
        return Command(
            goto="supervisor", update={**_failed(APPROVAL_NODE, error), "pending_action": None}
        )

    def response_failed(state: AgentState, error: NodeError) -> Command[str]:
        update = _failed("response_agent", error)
        fallback = fallback_answer(state, update["errors"][0].code)
        return Command(goto=END, update={**update, **fallback})

    def input_guard_failed(state: AgentState, error: NodeError) -> Command[Literal["refuse"]]:
        check = InputCheck(action="refuse", reason="unverified", degraded="input guard failed")
        return Command(goto="refuse", update={**_failed(INPUT_NODE, error), "input_check": check})

    def output_guard_failed(state: AgentState, error: NodeError) -> Command[str]:
        answer = (state.get("answer") or AnswerInfo()).model_copy(
            update={
                "degraded": True,
                "validation": OutputCheck(
                    status="unverified", issues=["The answer checks could not run."]
                ),
            }
        )
        return Command(
            goto=after_response(state), update={**_failed(OUTPUT_NODE, error), "answer": answer}
        )

    def recall_failed(state: AgentState, error: NodeError) -> Command[Literal["supervisor"]]:
        return Command(goto="supervisor", update=_failed(RECALL_NODE, error))

    def save_failed(state: AgentState, error: NodeError) -> Command[str]:
        return Command(goto=after_save(state), update=_failed(SAVE_NODE, error))

    def summary_failed(state: AgentState, error: NodeError) -> Command[str]:
        return Command(goto=END, update=_failed("summarize_memory", error))

    # Every node runs inside the turn's time budget and can be failed on purpose in dev/test
    # (resilience/guard.py). Work before the answer (search, research, tools) keeps the
    # answer's reserve back. Three kinds of node are never capped by it: the input guard (a
    # starved security check would fail closed and refuse everything), the supervisor (it
    # decides *to* answer when time runs short, so it must always run), and the answer and its
    # checks (they use whatever is left; the deadline already sits before the hard timeout).
    faults = deps.resilience.faults if deps.resilience and s.fault_injection_allowed else None
    before_answer = g.answer_reserve_s

    def node(name: str, fn: Any, reserve_s: float | None) -> Any:
        return resilient_node(name, fn, faults=faults, reserve_s=reserve_s)

    builder = StateGraph(AgentState, context_schema=AgentContext)
    builder.add_node("begin_turn", begin_turn)
    builder.add_node(
        "supervisor",
        node("supervisor", supervisor, None),
        destinations=("retrieval_agent", "response_agent")
        + (("research_agent",) if researching else ())
        + (("tool_agent",) if deps.tools is not None else ()),
        retry_policy=_RETRY,
        timeout=g.supervisor_timeout_s,
        error_handler=supervisor_failed,
    )
    builder.add_node(
        "retrieval_agent",
        node("retrieval_agent", retrieval, before_answer),
        retry_policy=_RETRY,
        timeout=g.retrieval_timeout_s,
        error_handler=retrieval_failed,
    )
    if researching:
        assert deps.documents is not None  # noqa: S101 - checked by ``researching``
        # No node retry: a research run is many LLM calls; repeating it all on a transient
        # error would double the cost. Its own nodes degrade instead (research/graph.py).
        builder.add_node(
            "research_agent",
            node(
                "research_agent",
                ResearchAgent(
                    deps.llm.for_slot(ModelSlot.WORKER),
                    deps.documents,
                    deps.retriever,
                    s.research,
                    s.bank_name,
                ),
                before_answer,
            ),
            timeout=s.research.timeout_s,
            error_handler=research_failed,
        )
        builder.add_edge("research_agent", "supervisor")
    if deps.tools is not None:
        # No node retry for tools: a retry would repeat calls (and their activity events).
        # Read-only MCP calls are cheap to repeat, but the step as a whole is not idempotent.
        builder.add_node(
            "tool_agent",
            node(
                "tool_agent",
                ToolAgent(deps.llm.for_slot(ModelSlot.WORKER), deps.tools, s.tools, s.bank_name),
                before_answer,
            ),
            destinations=("supervisor", APPROVAL_NODE),
            timeout=g.tools_timeout_s,
            error_handler=tools_failed,
        )
        # No timeout: the node waits for a person (the pause itself takes no time in the run;
        # the timeout would only cover the approved call, which the MCP client bounds).
        builder.add_node(
            APPROVAL_NODE,
            node(APPROVAL_NODE, ApprovalNode(deps.tools), None),
            error_handler=approval_failed,
        )
        builder.add_edge(APPROVAL_NODE, "supervisor")
    # No node-level retry for the response: tokens may already have streamed to the user, and
    # a retry would stream a second answer after the first. Model fallbacks handle provider
    # failures inside the call instead.
    builder.add_node(
        "response_agent",
        node("response_agent", response, 0.0),
        timeout=g.response_timeout_s,
        error_handler=response_failed,
    )
    builder.add_node(
        "summarize_memory",
        node("summarize_memory", summarizer, 0.0),
        error_handler=summary_failed,
    )

    if deps.memory is not None and saver is not None:
        # Capped like search: a slow memory store may not eat into the answer's time.
        builder.add_node(
            RECALL_NODE,
            node(RECALL_NODE, RecallMemory(deps.memory), before_answer),
            error_handler=recall_failed,
        )
        builder.add_edge(RECALL_NODE, "supervisor")
        builder.add_node(SAVE_NODE, node(SAVE_NODE, saver, 0.0), error_handler=save_failed)
        builder.add_conditional_edges(SAVE_NODE, after_save, ["summarize_memory", END])

    builder.add_edge(START, "begin_turn")
    builder.add_edge("retrieval_agent", "supervisor")
    if guards:
        guard_model = deps.llm.for_slot(ModelSlot.GUARD)
        builder.add_node(
            INPUT_NODE,
            node(INPUT_NODE, InputGuard(guard_model, s.guardrails, s.bank_name, first), None),
            destinations=(first, REFUSE_NODE),
            error_handler=input_guard_failed,
        )
        builder.add_node(REFUSE_NODE, Refuse(s.bank_name))
        # No timeout here: the grounding call has its own, and a timeout would drop the answer.
        builder.add_node(
            OUTPUT_NODE,
            node(
                OUTPUT_NODE,
                OutputGuard(guard_model, s.guardrails, g, s.bank_name, after_response),
                0.0,
            ),
            destinations=("response_agent", *endings),
            error_handler=output_guard_failed,
        )
        builder.add_edge("begin_turn", INPUT_NODE)
        builder.add_conditional_edges(REFUSE_NODE, after_response, list(endings))
        builder.add_edge("response_agent", OUTPUT_NODE)
    else:
        builder.add_edge("begin_turn", first)
        builder.add_conditional_edges("response_agent", after_response, list(endings))
    builder.add_edge("summarize_memory", END)
    return builder


def compile_graph(deps: GraphDeps, checkpointer: BaseCheckpointSaver[Any] | None) -> AgentGraph:
    return build_graph(deps).compile(checkpointer=checkpointer, name="helix_assistant")
