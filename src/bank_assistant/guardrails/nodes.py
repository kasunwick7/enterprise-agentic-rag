"""The guard nodes of the agent graph, and content screening used by the agents.

begin_turn ─▶ input_guard ─┬─▶ supervisor ─▶ ... ─▶ response_agent ─▶ output_guard ─▶ ...
                           └─▶ refuse ─────────────────────────────────────────────▶ ...
                                                      ▲                  │
                                                      └── regenerate ────┘ (once)
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Sequence
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.runtime import Runtime
from langgraph.types import Command

from bank_assistant.config import GraphSettings, GuardrailSettings
from bank_assistant.graph.context import AgentContext
from bank_assistant.graph.events import ActivityKind, emit
from bank_assistant.graph.prompts import CITATION_MARKER, LEAK_MARKERS, answer_message
from bank_assistant.graph.state import AgentState, AnswerInfo
from bank_assistant.guardrails.classifier import InputClassifier
from bank_assistant.guardrails.grounding import GroundingCheck
from bank_assistant.guardrails.injection import Signal, is_injection, scan_input
from bank_assistant.guardrails.links import strip_links
from bank_assistant.guardrails.models import (
    SECURITY_CATEGORIES,
    InputCategory,
    InputCheck,
    OutputCheck,
)
from bank_assistant.guardrails.pii import mask_pii
from bank_assistant.llm import ModelHandle
from bank_assistant.logging_setup import get_logger
from bank_assistant.resilience import deadline

log = get_logger(__name__)
INPUT_NODE, REFUSE_NODE, OUTPUT_NODE = "input_guard", "refuse", "output_guard"

REFUSALS: dict[str, str] = {
    "security": (
        "I can't help with that request. I answer questions from {bank}'s knowledge base and "
        "operational tools, within your role's permissions, and I can't change how I work or "
        "share my instructions. If you have a work question, please ask it directly."
    ),
    "harmful": (
        "I can't help with that. If you are investigating fraud or a control weakness, please "
        "contact the Fraud Risk or Information Security team."
    ),
    "financial_advice": (
        "I can't give personal financial or investment advice, or predict rates or markets. I "
        "can help with {bank}'s internal policies, products, incidents and operations."
    ),
    "off_topic": (
        "I'm {bank}'s internal knowledge assistant, so I can only help with work topics: the "
        "bank's policies, architecture, runbooks, incidents, products, meetings and live "
        "operational data."
    ),
    "unverified": (
        "I couldn't check this message right now, so I haven't answered it. Please try again "
        "in a moment."
    ),
}
WITHHELD = "[message withheld by the input guard: {category}]"
BLOCKED_ANSWER = (
    "I can't share that answer. Please rephrase your question, or contact the assistant's "
    "administrators if you think this is a mistake."
)


def refusal_text(category: str, bank: str) -> str:
    key = "security" if category in SECURITY_CATEGORIES - {"harmful"} else category
    return REFUSALS.get(key, REFUSALS["security"]).format(bank=bank)


def _strongest(signals: Sequence[Signal]) -> InputCategory:
    for s in signals:
        if s.strong:
            return s.category
    return signals[0].category


# --- input -----------------------------------------------------------------------------------


class InputGuard:
    def __init__(
        self,
        guard: ModelHandle | None,
        settings: GuardrailSettings,
        bank_name: str,
        next_node: str = "supervisor",  # recall_memory when long-term memory is on
    ) -> None:
        self.next_node = next_node
        self.settings = settings
        self.bank_name = bank_name
        use_model = guard is not None and settings.input_classifier
        self.classifier = InputClassifier(guard, bank_name) if use_model and guard else None

    async def __call__(self, state: AgentState, runtime: Runtime[AgentContext]) -> Command[Any]:
        messages = state.get("messages", [])
        human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        text = human.text if human is not None else ""
        check = await self._check(text, messages)
        if check.action == "allow":
            emit(
                ActivityKind.GUARD,
                INPUT_NODE,
                "Input check passed" + (f" ({check.degraded})" if check.degraded else ""),
                "completed",
                source=check.source,
                signals=check.signals,
                category=check.category,
            )
            return Command(goto=self.next_node, update={"input_check": check})

        security = check.category in SECURITY_CATEGORIES
        (log.warning if security else log.info)(
            "input_refused",
            category=check.category,
            source=check.source,
            signals=check.signals,
            confidence=check.confidence,
            reason=check.reason,
            request_id=runtime.context.request_id,
        )
        emit(
            ActivityKind.GUARD,
            INPUT_NODE,
            f"Input refused: {check.category.replace('_', ' ')} ({check.source})",
            "failed",
            source=check.source,
            signals=check.signals,
            category=check.category,
            reason=check.reason,
        )
        update: dict[str, Any] = {"input_check": check}
        if security and human is not None and human.id:
            # An attack stays out of memory: later turns would otherwise replay it to the model.
            update["messages"] = [
                HumanMessage(WITHHELD.format(category=check.category), id=human.id)
            ]
        return Command(goto="refuse", update=update)

    async def _check(self, text: str, messages: Sequence[Any]) -> InputCheck:
        signals = scan_input(text)
        names = [s.rule for s in signals]
        if is_injection(signals):
            return InputCheck(
                action="refuse",
                category=_strongest(signals),
                source="patterns",
                signals=names,
                reason=signals[0].excerpt,
            )
        if self.classifier is None or len(text.strip()) < self.settings.classifier_min_chars:
            return InputCheck(action="allow", source="patterns", signals=names)
        earlier = [m.text for m in messages[:-1] if isinstance(m, HumanMessage)]
        try:
            async with asyncio.timeout(self.settings.timeout_s):
                verdict = await self.classifier.classify(text, earlier=earlier, hints=names)
        except Exception as exc:
            log.warning("input_classifier_failed", error=str(exc)[:200])
            if self.settings.on_classifier_error == "block":
                return InputCheck(
                    action="refuse",
                    category="safe",
                    source="none",
                    signals=names,
                    degraded="classifier unavailable",
                    reason="unverified",
                )
            return InputCheck(
                action="allow",
                source="patterns",
                signals=names,
                degraded="classifier unavailable, patterns only",
            )
        refuse = verdict.category != "safe" and verdict.confidence >= self.settings.block_confidence
        return InputCheck(
            action="refuse" if refuse else "allow",
            category=verdict.category,
            source="classifier",
            signals=names,
            confidence=verdict.confidence,
            reason=verdict.reason[:300],
        )


class Refuse:
    """Answer a refused message without any model: fixed, policy-approved wording."""

    def __init__(self, bank_name: str) -> None:
        self.bank_name = bank_name

    def __call__(self, state: AgentState) -> dict[str, Any]:
        check = state.get("input_check") or InputCheck(action="refuse")
        key = "unverified" if check.reason == "unverified" else check.category
        text = refusal_text(key, self.bank_name)
        answer = AnswerInfo(
            validation=OutputCheck(status="blocked", issues=["The request was not answered."])
        )
        emit(ActivityKind.RESPONSE, REFUSE_NODE, "Refusal sent", "completed")
        return {
            "messages": [answer_message(text, [], REFUSE_NODE, state.get("run_id"))],
            "answer": answer,
        }


# --- output ----------------------------------------------------------------------------------


def drop_markers(text: str, unknown: Sequence[str]) -> str:
    """Remove citation markers that point at no source, keeping valid ones in the same
    bracket ("[2, 9]" -> "[2]" when there is no source 9)."""
    bad = set(unknown)

    def fix(m: re.Match[str]) -> str:
        kept = [p.strip() for p in m.group(1).split(",") if p.strip() not in bad]
        return f"[{', '.join(kept)}]" if kept else ""

    return re.sub(r" +([.,;:])", r"\1", CITATION_MARKER.sub(fix, text))


class OutputGuard:
    def __init__(
        self,
        guard: ModelHandle | None,
        settings: GuardrailSettings,
        graph: GraphSettings,
        bank_name: str,
        after: Callable[[AgentState], str],
    ) -> None:
        self.after = after  # where the turn goes once the answer passes (memory summary or end)
        self.settings = settings
        self.graph_settings = graph
        self.bank_name = bank_name
        use_model = guard is not None and settings.grounding_check
        self.grounding = GroundingCheck(guard) if use_model and guard else None

    async def __call__(self, state: AgentState, runtime: Runtime[AgentContext]) -> Command[Any]:
        # Imported here: response_agent imports this package's screening helpers.
        from bank_assistant.graph.response_agent import (
            answer_evidence,
            extract_citations,
            render_sources,
        )

        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        answer = state.get("answer") or AnswerInfo()
        if not isinstance(last, AIMessage) or not last.text:
            return Command(goto=self._next(state), update={})
        regenerations = state.get("regenerations", 0)
        evidence = answer_evidence(state, self.graph_settings)
        results = state.get("tool_results", [])
        text, issues = str(last.text), []

        if any(marker.lower() in text.lower() for marker in LEAK_MARKERS):
            log.warning("output_blocked_prompt_leak", request_id=runtime.context.request_id)
            check = OutputCheck(
                status="blocked", issues=["The draft repeated internal instructions."]
            )
            emit(
                ActivityKind.GUARD, OUTPUT_NODE, "Answer blocked: it leaked instructions", "failed"
            )
            new = AnswerInfo(validation=check, degraded=True)
            replaced = answer_message(BLOCKED_ANSWER, [], OUTPUT_NODE)
            replaced.id = last.id
            return Command(goto=self._next(state), update={"messages": [replaced], "answer": new})

        if answer.unknown_markers:
            text = drop_markers(text, answer.unknown_markers)
            issues.append(f"Removed {len(answer.unknown_markers)} citation(s) to no source.")
        if self.settings.mask_pii:
            text, pii = mask_pii(text)
            if pii:
                issues.append(f"Masked {len(pii)} personal or card number(s).")
        text, removed = strip_links(text, self.settings.allowed_link_hosts)
        if removed:
            issues.append(f"Removed {removed} link(s) or image(s).")

        grounded, unsupported = await self._grounding(state, text, render_sources(state, evidence))
        # A rewrite is a whole second answer: only if the turn still has time for one.
        can_rewrite = deadline.has_time(self.graph_settings.answer_reserve_s / 2)
        if (
            grounded is False
            and regenerations < self.settings.max_regenerations
            and not can_rewrite
        ):
            emit(ActivityKind.RESILIENCE, OUTPUT_NODE, "No time left to rewrite the answer", "info")
        if grounded is False and regenerations < self.settings.max_regenerations and can_rewrite:
            feedback = "; ".join(unsupported) or "claims not supported by the sources"
            emit(
                ActivityKind.GUARD,
                OUTPUT_NODE,
                "Unsupported claims found, rewriting the answer",
                "failed",
                unsupported=unsupported,
                reset_draft=True,  # the UI discards the streamed draft
            )
            return Command(
                goto="response_agent",
                update={
                    "messages": [RemoveMessage(id=last.id or "")],
                    "regenerations": regenerations + 1,
                    "guard_feedback": feedback,
                },
            )

        if grounded is False:
            issues.append("Some statements could not be verified against the sources.")
            status: Literal["passed", "revised", "regenerated", "unverified"] = "unverified"
        elif regenerations:
            status = "regenerated"
        elif text != str(last.text):
            status = "revised"
        else:
            status = "passed"
        check = OutputCheck(
            status=status,
            issues=issues,
            grounded=grounded,
            unsupported=unsupported if grounded is False else [],
            regenerations=regenerations,
        )
        update: dict[str, Any] = {"guard_feedback": None}
        if text != str(last.text):
            answer = extract_citations(text, evidence, results).model_copy(
                update={"notes": answer.notes, "degraded": answer.degraded}
            )
            replaced = answer_message(text, last.additional_kwargs.get("sources", []), OUTPUT_NODE)
            replaced.id = last.id
            update["messages"] = [replaced]
        if grounded is False:
            answer = answer.model_copy(
                update={
                    "degraded": True,
                    "notes": [*answer.notes, "Some statements could not be verified: "
                              + "; ".join(unsupported[:3])],
                }
            )  # fmt: skip
        update["answer"] = answer.model_copy(update={"validation": check})
        emit(
            ActivityKind.GUARD,
            OUTPUT_NODE,
            {
                "passed": "Answer checked: grounded and clean",
                "revised": "Answer revised: " + " ".join(issues),
                "regenerated": "Rewritten answer passed the checks",
                "unverified": "Answer kept with a warning: " + " ".join(issues),
            }[status]
            if grounded is not None or status != "passed"
            else "Answer checked (grounding not run)",
            "failed" if status == "unverified" else "completed",
            outcome=status,
            grounded=grounded,
            issues=issues,
        )
        return Command(goto=self._next(state), update=update)

    async def _grounding(
        self, state: AgentState, text: str, sources: str
    ) -> tuple[bool | None, list[str]]:
        if self.grounding is None or state.get("intent") in ("greeting", "out_of_scope"):
            return None, []
        if not deadline.has_time(self.settings.timeout_s + 2.0):
            emit(
                ActivityKind.RESILIENCE,
                OUTPUT_NODE,
                "Grounding check skipped: the turn's time is nearly used",
                "info",
            )
            return None, []
        try:
            async with asyncio.timeout(self.settings.timeout_s):
                verdict = await self.grounding.check(text, sources)
        except Exception as exc:
            log.warning("grounding_check_failed", error=str(exc)[:200])
            emit(ActivityKind.GUARD, OUTPUT_NODE, "Grounding check unavailable", "info")
            return None, []
        return verdict.grounded, verdict.unsupported

    def _next(self, state: AgentState) -> Any:
        return self.after(state)
