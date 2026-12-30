"""The research subgraph on its own: plan, explore, fan out, recurse, reduce, degrade."""

from __future__ import annotations

import datetime as dt
from typing import Any

from bank_assistant.auth.principal import Role
from bank_assistant.config import (
    LLMSettings,
    ModelSlot,
    ModelSpec,
    ResearchSettings,
    Settings,
    StructuredOutputMethod,
)
from bank_assistant.graph.context import AgentContext
from bank_assistant.knowledge.models import AccessLevel, DocumentType
from bank_assistant.llm import LLMFactory
from bank_assistant.research.graph import (
    ResearchDeps,
    ResearchGraph,
    pack,
    reset_budget,
    start_budget,
)
from bank_assistant.research.interpreter import run_program
from bank_assistant.research.models import ResearchReport, Section
from bank_assistant.research.prompts import plan_system
from bank_assistant.research.workspace import Workspace
from tests.fakes import ScriptedChatModel
from tests.unit.graph.harness import user
from tests.unit.research.support import ResearchBrain, corpus

TODAY = dt.date(2026, 12, 28)


def build(
    settings: Settings,
    brain: Any,
    research: ResearchSettings | None = None,
    *,
    replies: list[Any] | None = None,
    search: Any = None,
) -> tuple[ResearchGraph, ScriptedChatModel]:
    spec = ModelSpec(
        model="google_genai:worker", structured_output=StructuredOutputMethod.JSON_PROMPT
    )
    s = settings.model_copy(
        update={
            "llm": LLMSettings(router=spec, guard=spec, worker=spec, synthesizer=spec, fallbacks={})
        }
    )
    model = ScriptedChatModel(replies=list(replies or []), respond=brain)
    factory = LLMFactory(s, builder=lambda _spec, _s: model)
    docs = corpus()

    async def load() -> list[Any]:
        return docs

    graph = ResearchGraph(
        ResearchDeps(
            settings=research or ResearchSettings(),
            worker=factory.for_slot(ModelSlot.WORKER),
            load_documents=load,
            search_for=lambda _ctx: search,
            bank_name="Helix Bank",
        )
    )
    return graph, model


async def research(
    graph: ResearchGraph,
    question: str = "Recurring incident causes?",
    role: Role = Role.ANALYST,
    limit: int = 16,
) -> ResearchReport:
    token = start_budget(limit)
    try:
        out = await graph.graph.ainvoke(
            {"question": question, "depth": 0},
            context=AgentContext(principal=user(role), request_id="r1", today=TODAY),
        )
    finally:
        reset_budget(token)
    report: ResearchReport = out["report"]
    return report


def section(sid: str, size: int) -> Section:
    return Section(
        id=sid,
        doc_id="INC-1",
        title="t",
        heading=sid,
        document_type="incident",
        department="payments",
        access_level=AccessLevel.INTERNAL,
        created_date="2026-01-01",
        page_start=1,
        page_end=1,
        text="x" * size,
    )


# --- packing --------------------------------------------------------------------------------


def test_pack_is_balanced_and_keeps_order() -> None:
    batches = pack([section(f"S{i}", 100) for i in range(1, 42)], 4000)
    assert [len(b) for b in batches] == [21, 20]  # not 40 + 1
    assert [s.id for b in batches for s in b] == [f"S{i}" for i in range(1, 42)]


def test_pack_gives_an_oversized_section_its_own_batch() -> None:
    batches = pack([section("S1", 100), section("S2", 9000), section("S3", 100)], 4000)
    assert [[s.id for s in b] for b in batches] == [["S1"], ["S2"], ["S3"]]
    assert pack([], 4000) == []


# --- the main path --------------------------------------------------------------------------


async def test_program_selects_sections_analysts_cite_them_reduce_merges(
    settings: Settings,
) -> None:
    brain = ResearchBrain()
    graph, _ = build(settings, brain)
    report = await research(graph)

    # The analyst (confidential clearance) sees 4 incidents x 2 sections; one batch suffices.
    assert brain.counts == {"plan": 1, "analyze": 1, "reduce": 1}
    assert report.notes[0] == "4 incidents"
    assert "connection_pool_exhaustion: 2" in report.notes
    assert report.summary == "Pool exhaustion recurred."
    assert [f.claim for f in report.findings] == ["Merged finding"]
    assert len(report.sections) == 8
    assert {s.doc_id for s in report.sections} == {
        "INC-2025-0012",
        "INC-2026-0004",
        "INC-2026-0015",
        "INC-2026-0044",
    }
    assert report.llm_calls == 3
    assert report.depth_reached == 0
    assert report.degraded == []
    assert "list_documents" in report.code


async def test_a_viewer_program_cannot_reach_confidential_documents(settings: Settings) -> None:
    program = 'collect("INC-2026-0044")\ncollect("INC-2026-0004", "Summary")'
    graph, _ = build(settings, ResearchBrain(program))
    report = await research(graph, role=Role.VIEWER)
    assert {s.doc_id for s in report.sections} == {"INC-2026-0004"}


async def test_the_planner_sees_only_what_the_caller_may_read(settings: Settings) -> None:
    graph, model = build(settings, ResearchBrain())
    await research(graph, role=Role.VIEWER)
    plan_prompt = str(model.calls[0][0].content)
    assert "- incident: 3 - Summary; Root Cause; Action Items" in plan_prompt  # not 4


async def test_invented_evidence_ids_are_dropped(settings: Settings) -> None:
    graph, _ = build(settings, ResearchBrain(invent=True), ResearchSettings(batch_chars=100_000))
    report = await research(graph)
    assert all("S999" not in f.evidence for f in report.findings)


# --- recursion ------------------------------------------------------------------------------


async def test_too_much_material_is_delegated_one_level_deeper(settings: Settings) -> None:
    brain = ResearchBrain()
    # 8 sections of ~50-60 characters in batches of at most 120: more than max_batches=2
    # batches, so depth 0 delegates 2 groups, which split again until they fit.
    graph, _ = build(settings, brain, ResearchSettings(batch_chars=120, max_batches=2, max_depth=2))
    report = await research(graph)

    assert report.depth_reached >= 1
    analysed = sorted(sid for batch in brain.batches for sid in batch)
    assert analysed == sorted(f"S{i}" for i in range(1, 9))  # nothing lost on the way down
    assert report.degraded == []
    assert len(report.sections) == 8  # child levels' sections come back up with the findings


async def test_at_max_depth_material_is_dropped_and_reported(settings: Settings) -> None:
    brain = ResearchBrain()
    graph, _ = build(settings, brain, ResearchSettings(batch_chars=120, max_batches=2, max_depth=0))
    report = await research(graph)
    assert report.depth_reached == 0
    assert brain.counts["analyze"] == 2
    assert any("not analysed (depth limit)" in d for d in report.degraded)


async def test_the_call_budget_bounds_the_whole_recursion(settings: Settings) -> None:
    brain = ResearchBrain()
    graph, _ = build(settings, brain, ResearchSettings(batch_chars=120, max_batches=2, max_depth=2))
    report = await research(graph, limit=3)  # plan + 2 analyses, then nothing
    assert sum(brain.counts.values()) == 3
    assert any("budget ran out" in d for d in report.degraded)


# --- degradation ----------------------------------------------------------------------------


async def test_a_broken_program_is_repaired_once(settings: Settings) -> None:
    brain = ResearchBrain(["import os", 'collect("INC-2026-0004", "Summary")'])
    graph, _ = build(settings, brain)
    report = await research(graph)
    assert brain.counts["plan"] == 2
    assert [s.doc_id for s in report.sections] == ["INC-2026-0004"]
    assert report.degraded == []
    assert report.code == 'collect("INC-2026-0004", "Summary")'


async def test_when_repair_fails_too_a_plain_search_is_used(settings: Settings) -> None:
    searched: list[str] = []

    def search(query: str, k: int, kind: Any = None) -> list[tuple[str, str, float]]:
        searched.append(query)
        return [("INC-2026-0015", "Root Cause", 0.7)]

    graph, _ = build(settings, ResearchBrain(["import os", "x = ().__class__"]), search=search)
    report = await research(graph, question="certificate outages?")
    assert searched == ["certificate outages?"]
    assert [s.doc_id for s in report.sections] == ["INC-2026-0015"]
    assert any("plain search was used" in d for d in report.degraded)


async def test_planner_outage_falls_back_to_search(settings: Settings) -> None:
    def search(query: str, k: int, kind: Any = None) -> list[tuple[str, str, float]]:
        return [("INC-2026-0004", "Summary", 0.9)]

    brain = ResearchBrain()
    graph, _ = build(settings, brain, replies=[RuntimeError("planner down")], search=search)
    report = await research(graph)
    assert [s.doc_id for s in report.sections] == ["INC-2026-0004"]
    assert any("planner was unavailable" in d for d in report.degraded)


async def test_failed_batches_still_hand_the_sections_to_the_answer(settings: Settings) -> None:
    brain = ResearchBrain()

    def failing(messages: list[Any]) -> Any:
        if "research analyst" in "\n".join(str(m.content) for m in messages):
            return RuntimeError("analyst down")
        return brain(messages)

    graph, _ = build(settings, failing)
    report = await research(graph)
    assert report.findings == []
    assert len(report.sections) == 8
    assert any("could not be analysed" in d for d in report.degraded)
    assert any("selected sections were used directly" in d for d in report.degraded)


async def test_the_example_program_in_the_planner_prompt_runs(settings: Settings) -> None:
    """Models copy the example, so it must work as written, and it must read the reviews as
    well as the reports: counting reports alone once missed a recurring cause."""
    system = plan_system(bank="B", today="T", max_search=4, max_sections=40, overview="")
    example = system.split('incidents in 2025?":\n')[1].split("\n\nReturn JSON")[0]
    asked: list[Any] = []

    def search(query: str, k: int, kind: Any = None) -> list[tuple[str, str, float]]:
        asked.append(kind)
        return [("POL-PAY-001", "Purpose", 0.9)]

    workspace = Workspace(corpus(), clearance=AccessLevel.INTERNAL, max_sections=40, search=search)
    result = await run_program(example, workspace.api(), timeout_s=5.0)

    assert result.error is None
    assert asked == [DocumentType.MEETING_NOTES]
    collected = {s.doc_id for s in workspace.sections()}
    assert {"INC-2025-0012", "POL-PAY-001"} <= collected
