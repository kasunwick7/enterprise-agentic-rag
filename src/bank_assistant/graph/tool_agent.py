"""Tool agent and approval node: live enterprise data, analysis, and actions a person approves.

Tool agent (a bounded ReAct loop):
    1. Show the LLM only the tools this user's role allows (``ToolExecutor.catalog``).
    2. The LLM answers with tool calls; the executor runs each one, re-checking permission.
    3. Results go back to the LLM as tool messages, each with an id (``T1``, ``T2``, ...).
    4. Repeat until the LLM stops calling tools, or the round or call budget runs out.

Two budgets stop a looping model: ``max_rounds`` LLM calls per step and ``max_calls_per_turn``
tool calls per turn. Hitting either ends the step with what was collected.

Human in the loop: a tool that changes data is never run by the loop. The loop records it as
``pending_action`` and ends; the graph then goes to the approval node, which pauses the run
with ``interrupt()``. The run is checkpointed, so the pause survives restarts and can wait as
long as it needs to. ``Command(resume={"approved": ..., "comment": ...})`` continues it:

    tool_agent ──(write requested)──▶ approval ──interrupt()──▶ ...person decides...
                                         │ resumed
                                         ▼
                           run the exact approved call, or record the rejection
                                         │
                                         ▼
                                     supervisor

On resume LangGraph re-runs the interrupted node *from its start*. That is why approval is its
own node with ``interrupt()`` first: nothing before the pause can run twice.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

from bank_assistant.config import ToolSettings
from bank_assistant.graph.context import AgentContext
from bank_assistant.graph.events import ActivityKind, Status, emit
from bank_assistant.graph.prompts import ASSISTANT_NAME, TOOL_AGENT_SYSTEM
from bank_assistant.graph.state import AgentState
from bank_assistant.llm import ModelHandle
from bank_assistant.logging_setup import get_logger
from bank_assistant.tools.executor import ToolExecutor, describe_args
from bank_assistant.tools.models import PendingAction, ToolResult, ToolSpec

log = get_logger(__name__)
NODE = "tool_agent"
APPROVAL_NODE: Literal["approval"] = "approval"


def result_id(n: int) -> str:
    return f"T{n}"


def _tool_message(result: ToolResult, call_id: str) -> ToolMessage:
    body = result.output if result.ok else f"ERROR: {result.error}"
    return ToolMessage(f"[{result.id}] {body}", tool_call_id=call_id, name=result.tool)


def _emit_result(result: ToolResult) -> None:
    status: Status = "completed" if result.ok else "failed"
    verb = "returned" if result.ok else "failed"
    emit(
        ActivityKind.TOOL,
        NODE,
        f"{result.title} {verb} ({result.id}, {result.duration_ms:.0f} ms)",
        status,
        id=result.id,
        tool=result.tool,
        ok=result.ok,
        error=result.error,
        duration_ms=result.duration_ms,
    )


class ToolAgent:
    def __init__(
        self, worker: ModelHandle, executor: ToolExecutor, settings: ToolSettings, bank_name: str
    ) -> None:
        self.worker = worker
        self.executor = executor
        self.settings = settings
        self.bank_name = bank_name

    async def __call__(
        self, state: AgentState, runtime: Runtime[AgentContext]
    ) -> Command[Literal["supervisor", "approval"]]:
        ctx = runtime.context
        step = state.get("active_step")
        task = (step.task if step else None) or ""
        catalog = await self.executor.catalog(ctx.principal)
        if not task or not catalog:
            emit(ActivityKind.TOOL, NODE, "No tools available for this request")
            return Command(goto="supervisor")

        specs = {s.name: s for s in catalog}
        llm = self.worker.with_tools([s.as_llm_tool() for s in catalog])
        prior: list[ToolResult] = list(state.get("tool_results", []))
        new: list[ToolResult] = []
        pending: PendingAction | None = None
        step_no = state.get("step_count", 0)
        emit(
            ActivityKind.TOOL,
            NODE,
            f"Working on: {task}",
            "started",
            task=task,
            tools=sorted(specs),
        )
        messages: list[AnyMessage] = [
            SystemMessage(
                TOOL_AGENT_SYSTEM.format(
                    assistant=ASSISTANT_NAME,
                    bank=self.bank_name,
                    today=ctx.today.isoformat(),
                    user=ctx.principal.name,
                    role=ctx.principal.role.value,
                )
            ),
            HumanMessage(f"Task: {task}"),
        ]

        for _round in range(self.settings.max_rounds):
            reply = await llm.ainvoke(messages)
            if not isinstance(reply, AIMessage) or not reply.tool_calls:
                break
            messages.append(reply)
            for call in reply.tool_calls:
                call_id = call.get("id") or f"call-{len(prior) + len(new)}"
                name, args = call["name"], dict(call.get("args") or {})
                spec = specs.get(name)
                used = len(prior) + len(new)
                rid = result_id(used + 1)

                if used >= self.settings.max_calls_per_turn:
                    messages.append(_refusal(call_id, name, "tool call budget for this turn used"))
                    continue
                if spec is not None and spec.needs_approval:
                    if pending is not None:
                        messages.append(_refusal(call_id, name, "one action at a time"))
                        continue
                    pending = self._pending(spec, args, rid, step_no)
                    messages.append(_refusal(call_id, name, "waiting for a person's approval"))
                    continue

                emit(
                    ActivityKind.TOOL,
                    NODE,
                    f"Calling {spec.title if spec else name}: {describe_args(args)}",
                    "started",
                    id=rid,
                    tool=name,
                    args=describe_args(args),
                )
                result = await self.executor.execute(
                    ctx.principal,
                    name,
                    args,
                    result_id=rid,
                    request_id=ctx.request_id,
                    step=step_no,
                    prior=prior + new,
                )
                _emit_result(result)
                new.append(result)
                messages.append(_tool_message(result, call_id))
            if pending is not None or len(prior) + len(new) >= self.settings.max_calls_per_turn:
                break
        else:
            emit(ActivityKind.TOOL, NODE, "Tool round limit reached, continuing with results")

        update: AgentState = {"tool_results": new}
        if pending is not None:
            emit(
                ActivityKind.TOOL,
                NODE,
                f"Approval needed: {pending.summary}",
                "info",
                id=pending.id,
                tool=pending.tool,
                approval="requested",
            )
            return Command(goto=APPROVAL_NODE, update={**update, "pending_action": pending})
        emit(
            ActivityKind.TOOL,
            NODE,
            f"Tool step finished: {sum(r.ok for r in new)} of {len(new)} calls succeeded",
            "completed",
        )
        return Command(goto="supervisor", update=update)

    @staticmethod
    def _pending(spec: ToolSpec, args: dict[str, Any], rid: str, step: int) -> PendingAction:
        # The summary is built from the arguments by code, not written by the LLM, so the card
        # shows exactly what will run.
        return PendingAction(
            id=rid,
            tool=spec.name,
            title=spec.title,
            args=args,
            summary=f"{spec.title}: {describe_args(args, limit=300)}",
            step=step,
        )


def _refusal(call_id: str, name: str, reason: str) -> ToolMessage:
    return ToolMessage(f"NOT RUN: {reason}", tool_call_id=call_id, name=name)


class ApprovalNode:
    def __init__(self, executor: ToolExecutor) -> None:
        self.executor = executor

    async def __call__(self, state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
        action = state.get("pending_action")
        if action is None:
            return {}
        # Everything above this line runs again on resume; keep it free of side effects.
        decision = interrupt(
            {
                "kind": "approval",
                "id": action.id,
                "tool": action.tool,
                "title": action.title,
                "args": action.args,
                "summary": action.summary,
            }
        )
        approved, comment = _parse_decision(decision)
        ctx = runtime.context
        if not approved:
            emit(ActivityKind.TOOL, APPROVAL_NODE, f"Rejected: {action.summary}", "failed")
            log.info("action_rejected", tool=action.tool, user_id=ctx.principal.user_id)
            result = ToolResult(
                id=action.id,
                tool=action.tool,
                title=action.title,
                args=action.args,
                ok=False,
                error="the user rejected this action" + (f": {comment}" if comment else ""),
                approval="rejected",
                step=action.step,
            )
        else:
            emit(ActivityKind.TOOL, APPROVAL_NODE, f"Approved: {action.summary}", "started")
            result = await self.executor.execute(
                ctx.principal,
                action.tool,
                action.args,
                result_id=action.id,
                request_id=ctx.request_id,
                step=action.step,
                prior=list(state.get("tool_results", [])),
                approved=True,
            )
            log.info("action_approved", tool=action.tool, ok=result.ok)
            _emit_result(result)
        # The answer is written in this (resumed) run, so it belongs to this run's trace.
        return {"tool_results": [result], "pending_action": None, "run_id": ctx.run_id}


def _parse_decision(value: Any) -> tuple[bool, str]:
    """The resume value comes from the API (validated there); accept only an explicit yes."""
    if isinstance(value, dict):
        comment = str(value.get("comment") or "")[:300]
        return value.get("approved") is True, comment
    return False, ""
