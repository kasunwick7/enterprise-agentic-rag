"""Breakers and faults around the real adapters: hybrid retrieval, model slots, MCP."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel

from bank_assistant.auth.principal import Role
from bank_assistant.config import ModelSlot, ModelSpec, Settings, StructuredOutputMethod
from bank_assistant.errors import RerankerError
from bank_assistant.knowledge.models import AccessLevel
from bank_assistant.llm import LLMFactory
from bank_assistant.resilience.breaker import BreakerBoard
from bank_assistant.resilience.faults import FaultInjector
from bank_assistant.resilience.guard import Resilience
from bank_assistant.retrieval.guarded import guard_retrieval
from bank_assistant.retrieval.hybrid import HybridRetriever
from tests.fakes import ScriptedChatModel
from tests.unit.graph.harness import user
from tests.unit.retrieval.test_hybrid import BrokenIndex, FakeEmbedder, FakeReranker, build
from tests.unit.tools.support import executor


def make_resilience(threshold: int = 3) -> Resilience:
    return Resilience(BreakerBoard(failure_threshold=threshold, recovery_s=60), FaultInjector())


async def guarded(r: Resilience, **parts: object) -> HybridRetriever:
    retriever = await build(**parts)  # type: ignore[arg-type]
    retriever.dense, retriever.sparse, retriever.embedder, retriever.reranker = guard_retrieval(  # type: ignore[assignment]
        r,
        dense=retriever.dense,
        sparse=retriever.sparse,
        embedder=retriever.embedder,
        reranker=retriever.reranker,
        index_timeout_s=1,
        embed_timeout_s=1,
        rerank_timeout_s=1,
    )
    return retriever


# --- retrieval ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fault", "degraded"),
    [
        ("retrieval.dense", "dense index unavailable"),
        ("retrieval.sparse", "sparse index unavailable"),
        ("retrieval.embedding", "embedding unavailable: semantic search skipped"),
        ("retrieval.reranker", "reranker unavailable: using fused ranking"),
    ],
)
async def test_each_retrieval_fault_degrades_to_its_fallback(fault: str, degraded: str) -> None:
    r = make_resilience()
    r.faults.set(fault)
    retriever = await guarded(r, reranker=FakeReranker(prefer="pool"))
    result = await retriever.search("pool exhaustion", clearance=AccessLevel.INTERNAL)
    assert result.hits, "one side still answers"
    assert degraded in result.diagnostics.degraded


async def test_both_indexes_down_is_reported_not_crashed() -> None:
    r = make_resilience()
    r.faults.set("vector_db")
    retriever = await guarded(r)
    with pytest.raises(Exception, match="all retrieval paths failed"):
        await retriever.search("pool", clearance=AccessLevel.INTERNAL)


async def test_an_index_outage_trips_its_breaker_and_stops_calls() -> None:
    r = make_resilience()
    broken = BrokenIndex()  # every namespace fails
    calls = 0
    query = broken.query

    async def counting(**kwargs: object) -> object:
        nonlocal calls
        calls += 1
        return await query(**kwargs)

    broken.query = counting  # type: ignore[method-assign]
    retriever = await guarded(r, dense=broken)
    for _ in range(2):  # internal clearance: 2 namespaces per search, so 4 failures >= 3
        first = await retriever.search("pool", clearance=AccessLevel.INTERNAL)
        assert "dense index unavailable" in first.diagnostics.degraded
    assert r.breakers.open_names() == ["retrieval.dense"]
    seen = calls
    for _ in range(3):
        result = await retriever.search("certificate", clearance=AccessLevel.INTERNAL)
        assert result.hits  # sparse keeps answering
    assert calls == seen  # the dense index was not called again while open


async def test_reranker_errors_of_any_type_fall_back_to_fused_order() -> None:
    class Crashing(FakeReranker):
        async def rerank(self, *a: object, **k: object) -> list:  # type: ignore[override, type-arg]
            raise KeyError("unexpected")

    retriever = await guarded(make_resilience(), reranker=Crashing())
    result = await retriever.search("pool", clearance=AccessLevel.INTERNAL)
    assert "reranker unavailable: using fused ranking" in result.diagnostics.degraded
    assert issubclass(RerankerError, Exception)


async def test_embedding_outage_is_counted_once_per_query() -> None:
    r = make_resilience(threshold=2)
    retriever = await guarded(r, embedder=FakeEmbedder(fail=True))
    for _ in range(2):
        await retriever.search("pool", clearance=AccessLevel.INTERNAL)
    assert r.breakers.open_names() == ["retrieval.embedding"]


# --- model slots -------------------------------------------------------------------------------


class Verdict(BaseModel):
    ok: bool


def slot_factory(
    settings: Settings, r: Resilience, primary: list[object], backup: list[object]
) -> tuple[LLMFactory, ScriptedChatModel, ScriptedChatModel]:
    llm = settings.llm.model_copy(
        update={
            "router": ModelSpec(
                model="google_genai:primary", structured_output=StructuredOutputMethod.JSON_PROMPT
            ),
            "fallbacks": {
                ModelSlot.ROUTER: [
                    ModelSpec(
                        model="google_genai:backup",
                        structured_output=StructuredOutputMethod.JSON_PROMPT,
                    )
                ]
            },
        }
    )
    models = {
        "primary": ScriptedChatModel(replies=list(primary)),
        "backup": ScriptedChatModel(replies=list(backup)),
    }
    factory = LLMFactory(
        settings.model_copy(update={"llm": llm}),
        builder=lambda spec, _s: models[spec.name],
        resilience=r,
    )
    return factory, models["primary"], models["backup"]


async def test_an_injected_primary_fault_uses_the_backup(settings: Settings) -> None:
    r = make_resilience()
    r.faults.set("llm.primary")
    factory, primary, backup = slot_factory(settings, r, ['{"ok": false}'], ['{"ok": true}'])
    out = await factory.for_slot(ModelSlot.ROUTER).structured(Verdict).ainvoke("q")
    assert out == Verdict(ok=True)
    assert primary.calls == []  # failed before reaching the model
    assert len(backup.calls) == 1


async def test_a_failing_primary_is_skipped_once_its_breaker_opens(settings: Settings) -> None:
    r = make_resilience(threshold=2)
    outage = [TimeoutError("primary slow")] * 2
    factory, primary, _ = slot_factory(settings, r, outage, ["a", "b", "c", "d"])
    chat = factory.for_slot(ModelSlot.ROUTER).chat()
    replies = [(await chat.ainvoke("hi")).content for _ in range(4)]
    assert replies == ["a", "b", "c", "d"]
    assert len(primary.calls) == 2  # calls 3 and 4 went straight to the backup
    assert r.breakers.open_names() == ["llm.router.primary"]
    [snap] = [b for b in r.breakers.snapshot() if b["name"] == "llm.router.primary"]
    assert snap["rejected"] == 2


async def test_breakers_are_per_slot_so_one_agent_does_not_pause_another(
    settings: Settings,
) -> None:
    r = make_resilience(threshold=1)
    factory, _, _ = slot_factory(settings, r, [TimeoutError()], ["backup"])
    await factory.for_slot(ModelSlot.ROUTER).chat().ainvoke("hi")
    assert r.breakers.open_names() == ["llm.router.primary"]
    assert r.breakers.get("llm.synthesizer.primary") is not None
    assert "llm.synthesizer.primary" not in r.breakers.open_names()


# --- MCP ---------------------------------------------------------------------------------------


async def test_mcp_fault_makes_tools_fail_cleanly(tmp_path: Path) -> None:
    r = make_resilience(threshold=2)
    tools, _ = executor(tmp_path, resilience=r)
    analyst = user(Role.ANALYST)
    assert [s.name for s in await tools.catalog(analyst)]  # healthy first: catalog cached
    r.faults.set("mcp")
    results = [
        await tools.execute(
            analyst, "list_services", {}, result_id=f"T{i}", request_id="r", step=1, prior=[]
        )
        for i in range(3)
    ]
    assert [x.ok for x in results] == [False, False, False]
    assert "injected fault" in (results[0].error or "")
    assert "circuit open" in (results[2].error or "")  # the third skipped the server
    assert r.breakers.open_names() == ["mcp"]


async def test_a_tool_refusal_is_not_an_outage(tmp_path: Path) -> None:
    r = make_resilience(threshold=1)
    tools, _ = executor(tmp_path, resilience=r)
    admin = user(Role.ADMIN)
    result = await tools.execute(
        admin,
        "get_card",
        {"card_id": "CARD-99999"},
        result_id="T1",
        request_id="r",
        step=1,
        prior=[],
    )
    assert not result.ok  # unknown card: the server answered
    assert r.breakers.open_names() == []
