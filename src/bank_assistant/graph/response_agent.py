"""Response agent: write the grounded answer, with numbered citations, as a streamed draft.

The answer is streamed token by token (LangGraph's ``messages`` stream picks up tokens from the
``synthesizer`` call). Citations are then resolved from the ``[n]`` markers in the text back to
the evidence that was shown, so the UI can link every claim to a document, section and page;
``[T1]`` markers resolve to tool results the same way.
Markers that point at nothing are recorded; the output guard (guardrails/nodes.py) removes them,
checks the draft against its sources and may send it back here once with what to fix.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.runtime import Runtime

from bank_assistant.config import GraphSettings
from bank_assistant.errors import LLMOutputError
from bank_assistant.graph.context import AgentContext
from bank_assistant.graph.events import ActivityKind, emit
from bank_assistant.graph.prompts import (
    ASSISTANT_NAME,
    CITATION_MARKER,
    GUARD_FEEDBACK,
    NOT_REMEMBERING,
    REMEMBERING,
    RESPONSE_SYSTEM,
    RESPONSE_USER,
    answer_message,
    render_documents,
    render_research,
    render_tool_results,
    render_user_notes,
    role_limits,
    with_sources,
)
from bank_assistant.graph.state import AgentState, AnswerInfo, Citation, ToolCitation
from bank_assistant.graph.supervisor import latest_question
from bank_assistant.llm import ModelHandle
from bank_assistant.retrieval.hybrid import Evidence
from bank_assistant.tools.models import ToolResult

NODE = "response_agent"


def link_named_sources(text: str, evidence: Sequence[Evidence]) -> str:
    """Add the missing ``[n]`` after each document an answer names but does not cite.

    Only for answers without a single valid marker: seen when research ran degraded and the
    model wrote "(INC-2026-0015)" throughout. Naming a document is already an attribution, so
    this only makes it one the reader can open. Documents not in the evidence stay unlinked."""
    if extract_citations(text, evidence, []).citations:
        return text
    first: dict[str, int] = {}
    for n, e in enumerate(evidence, start=1):
        first.setdefault(e.doc_id, n)
    for doc_id, n in first.items():
        text = re.sub(rf"\b{re.escape(doc_id)}\b", f"{doc_id} [{n}]", text, count=1)
    return text


def extract_citations(
    text: str, evidence: Sequence[Evidence], tool_results: Sequence[ToolResult] = ()
) -> AnswerInfo:
    used: list[str] = []
    for match in CITATION_MARKER.finditer(text):
        for item in match.group(1).split(","):
            if (marker := item.strip()) not in used:
                used.append(marker)
    citations, tool_citations, unknown = [], [], []
    results = {r.id: r for r in tool_results}
    for marker in used:
        if marker.startswith("T"):
            if (r := results.get(marker)) is not None:
                tool_citations.append(
                    ToolCitation(marker=marker, tool=r.tool, title=r.title, ok=r.ok)
                )
            else:
                unknown.append(marker)
            continue
        if not marker.isdigit():
            unknown.append(marker)
            continue
        n = int(marker)
        if 1 <= n <= len(evidence):
            e = evidence[n - 1]
            pages = (
                str(e.page_start) if e.page_start == e.page_end else f"{e.page_start}-{e.page_end}"
            )
            citations.append(
                Citation(
                    marker=n,
                    chunk_id=e.chunk_id,
                    doc_id=e.doc_id,
                    title=e.title,
                    section=e.section,
                    pages=pages,
                    access_level=e.access_level.value,
                )
            )
        else:
            unknown.append(marker)
    return AnswerInfo(citations=citations, tool_citations=tool_citations, unknown_markers=unknown)


def degradation_notes(state: AgentState) -> list[str]:
    notes: list[str] = []
    logs = state.get("retrievals", [])
    errors = state.get("errors", [])
    if any(r.error for r in logs) or any(e.node == "retrieval_agent" for e in errors):
        notes.append("Some knowledge-base searches failed, so results may be incomplete.")
    elif any(r.degraded for r in logs):
        notes.append("Search ran in a reduced mode, so results may be less precise.")
    if any(e.node == "supervisor" for e in errors):
        notes.append("Request planning was unavailable; a direct search was used.")
    report = state.get("research")
    if any(e.node == "research_agent" for e in errors):
        notes.append("The research step failed, so this answer may not cover every document.")
    elif report is not None and report.degraded:
        notes.append("Research ran with limits: " + "; ".join(report.degraded) + ".")
    results = state.get("tool_results", [])
    if any(e.node == "tool_agent" for e in errors) or any(
        not r.ok and r.approval != "rejected" for r in results
    ):
        notes.append("Some tool calls failed, so the operational data may be incomplete.")
    return notes


def answer_evidence(state: AgentState, settings: GraphSettings) -> list[Evidence]:
    """What the answer may cite, numbered [1], [2], ... in this order.

    Research-selected sections come first and are all kept (up to their own cap): the
    research findings cite them. Ranked search results fill the usual number of slots after."""
    evidence = state.get("evidence", [])
    report = state.get("research")
    if report is None or not report.sections:
        return evidence[: settings.max_evidence]
    wanted = {(s.doc_id, s.heading) for s in report.sections[: settings.max_research_evidence]}
    first = [e for e in evidence if (e.doc_id, e.section) in wanted]
    rest = [e for e in evidence if (e.doc_id, e.section) not in wanted]
    return first + rest[: max(0, settings.max_evidence - len(first))]


def research_numbers(state: AgentState, evidence: Sequence[Evidence]) -> dict[str, int]:
    """Research section id ("S4") -> the evidence number the answer cites it by."""
    report = state.get("research")
    if report is None:
        return {}
    position = {(e.doc_id, e.section): n for n, e in enumerate(evidence, start=1)}
    return {
        s.id: position[(s.doc_id, s.heading)]
        for s in report.sections
        if (s.doc_id, s.heading) in position
    }


class ResponseAgent:
    def __init__(
        self,
        synthesizer: ModelHandle,
        settings: GraphSettings,
        bank_name: str,
        remembers: bool = False,  # long-term memory is on
    ) -> None:
        self.remembers = remembers
        self._llm = synthesizer.chat()
        self.settings = settings
        self.bank_name = bank_name

    async def __call__(self, state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
        evidence = answer_evidence(state, self.settings)
        results = state.get("tool_results", [])
        notes = degradation_notes(state)
        sources = f"{len(evidence)} passages" + (
            f" and {len(results)} tool results" if results else ""
        )
        emit(
            ActivityKind.RESPONSE,
            NODE,
            f"Writing the answer from {sources}",
            "started",
            evidence=len(evidence),
            tool_results=len(results),
        )
        prompt = self._prompt(state, runtime.context, evidence, results, notes)
        reply = await self._llm.ainvoke(prompt)
        text = reply.text.strip()
        if not text:
            raise LLMOutputError("synthesizer returned an empty answer")
        if not results:
            text = link_named_sources(text, evidence)

        answer = extract_citations(text, evidence, results)
        answer.notes = notes
        answer.degraded = bool(notes)
        emit(
            ActivityKind.VALIDATION,
            NODE,
            f"Citations checked: {len(answer.citations) + len(answer.tool_citations)} valid, "
            f"{len(answer.unknown_markers)} pointing to no source",
            "failed" if answer.unknown_markers else "completed",
            valid=len(answer.citations) + len(answer.tool_citations),
            unknown=answer.unknown_markers,
        )
        emit(
            ActivityKind.RESPONSE,
            NODE,
            f"Draft answer ready with {len(answer.citations) + len(answer.tool_citations)} "
            "citations",
            "completed",
            citations=[c.doc_id for c in answer.citations]
            + [c.marker for c in answer.tool_citations],
            unknown_markers=answer.unknown_markers,
        )
        return {
            "messages": [_stored(text, answer, state.get("run_id"))],
            "answer": answer,
            "previous_evidence": list(evidence),
        }

    def _prompt(
        self,
        state: AgentState,
        ctx: AgentContext,
        evidence: Sequence[Evidence],
        results: Sequence[ToolResult],
        notes: list[str],
    ) -> list[AnyMessage]:
        p = ctx.principal
        messages = state.get("messages", [])
        prompt: list[AnyMessage] = [
            SystemMessage(
                RESPONSE_SYSTEM.format(
                    assistant=ASSISTANT_NAME,
                    bank=self.bank_name,
                    user=p.name,
                    role=p.role.value,
                    limits=role_limits(p),
                    remembering=REMEMBERING if self.remembers else NOT_REMEMBERING,
                    feedback=GUARD_FEEDBACK.format(claims=feedback)
                    if (feedback := state.get("guard_feedback"))
                    else "",
                )
            )
        ]
        if summary := state.get("summary"):
            prompt.append(SystemMessage(f"Summary of the earlier conversation:\n{summary}"))
        # Earlier turns as real chat messages (the model handles follow-ups better this way).
        # Only the final user/assistant text is kept: no evidence or tool chatter from past turns.
        for m in messages[-(self.settings.history_messages + 1) : -1]:
            if isinstance(m, HumanMessage):
                prompt.append(HumanMessage(m.text))
            elif isinstance(m, AIMessage) and m.text:
                prompt.append(AIMessage(with_sources(m)))
        note_text = "".join(f"\nNote: {n}" for n in notes)
        prompt.append(
            HumanMessage(
                RESPONSE_USER.format(
                    documents=render_documents(evidence),
                    tool_results=render_tool_results(results),
                    research=render_research(
                        state.get("research"), research_numbers(state, evidence)
                    ),
                    user_notes=render_user_notes(state.get("memories", [])),
                    notes=note_text + "\n" if note_text else "",
                    question=latest_question(messages),
                )
            )
        )
        return prompt


def render_sources(state: AgentState, evidence: Sequence[Evidence]) -> str:
    """Everything the answer was allowed to use, for the grounding check."""
    research = render_research(state.get("research"), research_numbers(state, evidence))
    return (
        f"<documents>\n{render_documents(evidence)}\n</documents>\n"
        f"<tool_results>\n{render_tool_results(state.get('tool_results', []))}\n</tool_results>\n"
        f"{research}"
        # Not citable, but an answer may mention them ("since you work in the cards team").
        f"{render_user_notes(state.get('memories', []))}"
    )


def fallback_answer(state: AgentState, reason: str) -> AgentState:
    """Used when the synthesizer fails: still useful, still cited, clearly degraded."""
    evidence = state.get("evidence", [])[:5]
    results = state.get("tool_results", [])
    lines = ["I'm sorry, I couldn't generate a full answer right now."]
    if done := [r for r in results if r.approval == "approved" and r.ok]:
        lines.append("These approved actions were completed:")
        lines.extend(f"- [{r.id}] {r.title}" for r in done)
    if evidence:
        lines.append("These documents look most relevant to your question:")
        seen: set[str] = set()
        for n, e in enumerate(evidence, start=1):
            if e.doc_id not in seen:
                seen.add(e.doc_id)
                lines.append(f"- [{n}] {e.doc_id}: {e.title} ({e.section})")
    lines.append("Please try again in a moment.")
    text = "\n".join(lines)
    answer = extract_citations(text, evidence, results)
    answer.degraded = True
    answer.notes = [*degradation_notes(state), f"Answer generation failed: {reason}"]
    return {"messages": [_stored(text, answer, state.get("run_id"))], "answer": answer}


def _stored(text: str, answer: AnswerInfo, run_id: str | None) -> AIMessage:
    sources = [
        {"marker": str(c.marker), "doc_id": c.doc_id, "title": c.title} for c in answer.citations
    ] + [{"marker": c.marker, "doc_id": c.tool, "title": c.title} for c in answer.tool_citations]
    return answer_message(text, sources, NODE, run_id)
