"""Build a real compiled graph with scripted LLMs and a fake retriever."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from bank_assistant.auth.principal import Principal, Role
from bank_assistant.config import (
    GraphSettings,
    GuardrailSettings,
    LLMSettings,
    MemorySettings,
    ModelSlot,
    ModelSpec,
    ResearchSettings,
    Settings,
    StructuredOutputMethod,
)
from bank_assistant.feedback.service import FeedbackService
from bank_assistant.graph.builder import GraphDeps, compile_graph
from bank_assistant.graph.memory import checkpoint_serializer
from bank_assistant.graph.service import ChatEvent, ChatService, FinalEvent, TokenEvent
from bank_assistant.knowledge.document_store import DocumentStore
from bank_assistant.knowledge.models import AccessLevel
from bank_assistant.llm import LLMFactory
from bank_assistant.memory.store import UserMemory
from bank_assistant.resilience.guard import Resilience
from bank_assistant.retrieval.filters import SearchFilters
from bank_assistant.retrieval.hybrid import Evidence, RetrievalDiagnostics, RetrievalResult, Scores
from bank_assistant.tools.executor import ToolExecutor
from tests.fakes import ScriptedChatModel


def ev(
    doc_id: str,
    rerank: float | None = 0.9,
    *,
    chunk: int = 0,
    level: AccessLevel = AccessLevel.INTERNAL,
    text: str = "",
) -> Evidence:
    return Evidence(
        chunk_id=f"{doc_id}#{chunk:03d}",
        doc_id=doc_id,
        title=f"Title of {doc_id}",
        section="Root Cause",
        document_type="incident",
        department="payments",
        access_level=level,
        created_date="2026-01-26",
        page_start=1,
        page_end=2,
        text=text or f"[{doc_id}] Title (incident)\nSection: Root Cause\n\nBody of {doc_id}.",
        scores=Scores(fused=0.5, rerank=rerank),
    )


def plan(
    intent: str = "knowledge",
    *searches: str | dict[str, Any],
    tool_task: str | None = None,
    research_task: str | None = None,
) -> str:
    items = [{"query": s} if isinstance(s, str) else s for s in searches]
    decision: dict[str, Any] = {"intent": intent, "rationale": "test plan", "searches": items}
    if tool_task:
        decision["tool_task"] = tool_task
    if research_task:
        decision["research_task"] = research_task
    return json.dumps(decision)


@dataclass
class FakeRetriever:
    """Maps query -> hits. A value that is an Exception is raised; ``default`` otherwise."""

    results: dict[str, Any] = field(default_factory=dict)
    default: Any = field(default_factory=list)
    calls: list[tuple[str, AccessLevel, SearchFilters | None]] = field(default_factory=list)

    async def search(
        self,
        query: str,
        *,
        clearance: AccessLevel,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
    ) -> RetrievalResult:
        self.calls.append((query, clearance, filters))
        hits = self.results.get(query, self.default)
        if isinstance(hits, BaseException):
            raise hits
        if not isinstance(hits, list):
            return hits  # type: ignore[no-any-return]  # deliberately malformed
        diagnostics = RetrievalDiagnostics(
            mode="hybrid", namespaces=[], filters=None, fusion="weighted", reranked=True
        )
        return RetrievalResult(query=query, hits=hits, diagnostics=diagnostics)


@dataclass
class Harness:
    service: ChatService
    router: ScriptedChatModel
    synthesizer: ScriptedChatModel
    worker: ScriptedChatModel
    retriever: Any
    guard: ScriptedChatModel
    models: dict[str, ScriptedChatModel] = field(default_factory=dict)

    @property
    def notes(self) -> UserMemory:
        assert self.service.memory is not None
        return self.service.memory

    async def turn(
        self, text: str, *, principal: Principal | None = None, thread: str = "t1"
    ) -> list[ChatEvent]:
        who = principal or user(Role.VIEWER)
        return [e async for e in self.service.stream_turn(who, thread, text)]

    async def decide(
        self,
        approved: bool,
        *,
        principal: Principal,
        thread: str = "t1",
        comment: str = "",
    ) -> list[ChatEvent]:
        events = self.service.resume_turn(principal, thread, approved=approved, comment=comment)
        return [e async for e in events]


def user(role: Role, user_id: str | None = None) -> Principal:
    uid = user_id or f"u-{role.value}"
    return Principal(user_id=uid, username=uid, role=role, display_name=f"Test {role.value}")


def final(events: list[ChatEvent]) -> FinalEvent:
    finals = [e for e in events if isinstance(e, FinalEvent)]
    assert len(finals) == 1, events
    return finals[0]


def streamed(events: list[ChatEvent]) -> str:
    return "".join(e.text for e in events if isinstance(e, TokenEvent))


def make_harness(
    base: Settings,
    *,
    router: list[str | Exception] | None = None,
    synthesizer: list[str | Exception] | None = None,
    worker: list[str | Exception] | None = None,
    retriever: Any = None,  # a FakeRetriever, or any Retriever (e.g. a real HybridRetriever)
    graph: GraphSettings | None = None,
    memory: MemorySettings | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    tools: ToolExecutor | None = None,
    documents: DocumentStore | None = None,
    research: ResearchSettings | None = None,
    respond: Any = None,  # the worker's computed replies (see ScriptedChatModel.respond)
    guard: list[Any] | None = None,  # the guard model's replies (classifier, grounding)
    guardrails: GuardrailSettings | None = None,
    resilience: Resilience | None = None,  # breakers and faults (ADR 010)
    fallbacks: dict[ModelSlot, list[str | Exception]] | None = None,  # backup model replies
    notes: UserMemory | None = None,  # long-term memory; off unless a test passes it
    feedback: FeedbackService | None = None,
) -> Harness:
    settings = base.model_copy(
        update={
            "llm": LLMSettings(
                router=ModelSpec(
                    model="google_genai:router",
                    structured_output=StructuredOutputMethod.JSON_PROMPT,
                ),
                guard=ModelSpec(
                    model="google_genai:guard",
                    structured_output=StructuredOutputMethod.JSON_PROMPT,
                ),
                worker=ModelSpec(
                    model="google_genai:worker",
                    structured_output=StructuredOutputMethod.JSON_PROMPT,
                ),
                memory=ModelSpec(  # scripted together with the worker
                    model="google_genai:worker",
                    structured_output=StructuredOutputMethod.JSON_PROMPT,
                ),
                synthesizer=ModelSpec(model="google_genai:synthesizer"),
                fallbacks={
                    slot: [
                        ModelSpec(
                            model=f"google_genai:{slot.value}-backup",
                            structured_output=StructuredOutputMethod.JSON_PROMPT,
                        )
                    ]
                    for slot in fallbacks or {}
                },
            ),
            "graph": graph or GraphSettings(),
            "memory": memory or MemorySettings(checkpointer="memory"),
            "research": research or ResearchSettings(),
            # Pattern checks always run; the model checks only when a test scripts the guard.
            "guardrails": guardrails
            or GuardrailSettings(input_classifier=bool(guard), grounding_check=bool(guard)),
        }
    )
    models = {
        "router": ScriptedChatModel(replies=list(router or [])),
        "guard": ScriptedChatModel(replies=list(guard or [])),
        "worker": ScriptedChatModel(replies=list(worker or []), respond=respond),
        "synthesizer": ScriptedChatModel(replies=list(synthesizer or [])),
        **{
            f"{slot.value}-backup": ScriptedChatModel(replies=list(replies))
            for slot, replies in (fallbacks or {}).items()
        },
    }
    llm = LLMFactory(settings, builder=lambda spec, _s: models[spec.name], resilience=resilience)
    fake_retriever = retriever or FakeRetriever()
    compiled = compile_graph(
        GraphDeps(
            settings=settings,
            llm=llm,
            retriever=fake_retriever,
            tools=tools,
            documents=documents,
            resilience=resilience,
            memory=notes,
        ),
        checkpointer or InMemorySaver(serde=checkpoint_serializer()),
    )
    return Harness(
        service=ChatService(
            compiled, settings, resilience=resilience, memory=notes, feedback=feedback
        ),
        router=models["router"],
        synthesizer=models["synthesizer"],
        worker=models["worker"],
        retriever=fake_retriever,
        guard=models["guard"],
        models=models,
    )
