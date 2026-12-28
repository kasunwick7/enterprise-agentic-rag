"""Response agent: write the grounded answer, with numbered citations, as a streamed draft.

The answer is streamed token by token (LangGraph's ``messages`` stream picks up tokens from the
``synthesizer`` call). Citations are then resolved from the ``[n]`` markers in the text back to
the evidence that was shown, so the UI can link every claim to a document, section and page;
``[T1]`` markers resolve to tool results the same way.
Markers that point at nothing are recorded; the output guard (Phase 8) will act on them.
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
    RESPONSE_SYSTEM,
    RESPONSE_USER,
    answer_message,
    render_documents,
    render_tool_results,
    with_sources,
)
from bank_assistant.graph.state import AgentState, AnswerInfo, Citation, ToolCitation
from bank_assistant.graph.supervisor import latest_question
from bank_assistant.llm import ModelHandle
from bank_assistant.retrieval.hybrid import Evidence
from bank_assistant.tools.models import ToolResult

NODE = "response_agent"
# [2], [1, 3], [T1] and mixed [2, T1]
_MARKER = re.compile(r"\[(T?\d{1,2}(?:\s*,\s*T?\d{1,2})*)\]")


def extract_citations(
    text: str, evidence: Sequence[Evidence], tool_results: Sequence[ToolResult] = ()
) -> AnswerInfo:
    used: list[str] = []
    for match in _MARKER.finditer(text):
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
    results = state.get("tool_results", [])
    if any(e.node == "tool_agent" for e in errors) or any(
        not r.ok and r.approval != "rejected" for r in results
    ):
        notes.append("Some tool calls failed, so the operational data may be incomplete.")
    return notes


class ResponseAgent:
    def __init__(self, synthesizer: ModelHandle, settings: GraphSettings, bank_name: str) -> None:
        self._llm = synthesizer.chat()
        self.settings = settings
        self.bank_name = bank_name

    async def __call__(self, state: AgentState, runtime: Runtime[AgentContext]) -> AgentState:
        evidence = state.get("evidence", [])[: self.settings.max_evidence]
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
            "messages": [_stored(text, answer)],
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
                    assistant=ASSISTANT_NAME, bank=self.bank_name, user=p.name, role=p.role.value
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
                    notes=note_text + "\n" if note_text else "",
                    question=latest_question(messages),
                )
            )
        )
        return prompt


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
    return {"messages": [_stored(text, answer)], "answer": answer}


def _stored(text: str, answer: AnswerInfo) -> AIMessage:
    sources = [
        {"marker": str(c.marker), "doc_id": c.doc_id, "title": c.title} for c in answer.citations
    ] + [{"marker": c.marker, "doc_id": c.tool, "title": c.title} for c in answer.tool_citations]
    return answer_message(text, sources, NODE)
