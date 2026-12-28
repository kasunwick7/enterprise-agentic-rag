"""Faults, guarded calls and the turn deadline."""

from __future__ import annotations

import asyncio
import time

import pytest

from bank_assistant.errors import (
    CircuitOpenError,
    ConfigurationError,
    EmbeddingError,
    InjectedFaultError,
    LLMError,
)
from bank_assistant.resilience import deadline, is_transient
from bank_assistant.resilience.breaker import BreakerBoard
from bank_assistant.resilience.faults import Fault, FaultInjector, parse_faults
from bank_assistant.resilience.guard import (
    Resilience,
    TurnBudgetError,
    error_for,
    resilient_node,
)

# --- fault specs -------------------------------------------------------------------------------


def test_fault_specs_parse_and_print() -> None:
    faults = parse_faults(" retrieval.dense , mcp:timeout,llm.primary:error@0.5,, ")
    assert faults == [
        Fault("retrieval.dense"),
        Fault("mcp", "timeout"),
        Fault("llm.primary", "error", 0.5),
    ]
    assert [str(f) for f in faults] == ["retrieval.dense", "mcp:timeout", "llm.primary@0.5"]


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("pinecon", "unknown fault target"),
        ("mcp:explode", "unknown fault mode"),
        ("mcp@2", "rate must be in"),
        ("mcp@often", "must be a number"),
    ],
)
def test_bad_fault_specs_are_rejected(spec: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_faults(spec)


@pytest.mark.parametrize(
    ("target", "name", "hit"),
    [
        ("retrieval.dense", "retrieval.dense", True),
        ("retrieval", "retrieval.sparse", True),
        ("retrieval.dense", "retrieval.dense2", False),
        ("llm.router", "llm.router.primary", True),
        ("llm.router", "llm.router.fallback1", True),
        ("llm.primary", "llm.synthesizer.primary", True),
        ("llm.primary", "llm.synthesizer.fallback1", False),
        ("vector_db", "retrieval.sparse", True),
        ("vector_db", "retrieval.reranker", False),
        ("pinecone", "retrieval.reranker", True),
        ("node.research_agent", "node.research_agent", True),
        ("node.research_agent", "node.research", False),
    ],
)
def test_targets_match_by_name_prefix_and_alias(target: str, name: str, hit: bool) -> None:
    assert Fault(target).matches(name) is hit


def test_intermittent_faults_use_the_rate() -> None:
    rolls = iter([0.1, 0.9, 0.4])
    faults = FaultInjector(random=lambda: next(rolls))
    faults.set("mcp@0.5")
    assert [faults.find("mcp") is not None for _ in range(3)] == [True, False, True]


def test_injection_is_impossible_in_production() -> None:
    faults = FaultInjector(enabled=False)
    with pytest.raises(ConfigurationError):
        faults.set("mcp")
    faults.faults = parse_faults("mcp")  # even if set behind its back
    assert faults.find("mcp") is None


async def test_fault_modes() -> None:
    faults = FaultInjector(slow_s=0.05)
    faults.set("mcp,sandbox:slow,retrieval.dense:timeout")
    with pytest.raises(InjectedFaultError):
        await faults.inject("mcp")
    t = time.perf_counter()
    await faults.inject("sandbox")
    assert time.perf_counter() - t >= 0.04  # Windows timers are ~15 ms coarse
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await faults.inject("retrieval.dense", 0.05)
    await faults.inject("llm.router.primary")  # no fault: returns at once
    assert faults.hits == {"mcp": 1, "sandbox:slow": 1, "retrieval.dense:timeout": 1}


# --- error types -------------------------------------------------------------------------------


def test_open_circuit_errors_keep_the_callers_type_but_are_not_retried() -> None:
    cls = error_for(EmbeddingError, CircuitOpenError)
    assert cls is error_for(EmbeddingError, CircuitOpenError)  # cached
    exc = cls("paused")
    assert isinstance(exc, EmbeddingError)
    assert isinstance(exc, CircuitOpenError)
    assert exc.code == "circuit_open"
    assert not is_transient(exc)
    injected = error_for(LLMError, InjectedFaultError)("boom")
    assert isinstance(injected, LLMError)
    assert is_transient(injected)  # behaves like a real outage
    assert error_for(CircuitOpenError, CircuitOpenError) is CircuitOpenError


# --- guarded calls -----------------------------------------------------------------------------


def resilience(threshold: int = 2) -> Resilience:
    return Resilience(BreakerBoard(failure_threshold=threshold, recovery_s=60), FaultInjector())


async def test_an_outage_opens_the_breaker_and_later_calls_skip_at_once() -> None:
    r = resilience()
    dep = r.dependency("retrieval.embedding", EmbeddingError, timeout_s=1, label="embedding")
    calls = 0

    async def down() -> list[float]:
        nonlocal calls
        calls += 1
        raise ConnectionError("unreachable")

    for _ in range(2):
        with pytest.raises(ConnectionError):
            await dep.call(down)
    t = time.perf_counter()
    with pytest.raises(EmbeddingError) as info:
        await dep.call(down)
    assert isinstance(info.value, CircuitOpenError)
    assert calls == 2  # the third call never reached the service
    assert time.perf_counter() - t < 0.05
    assert r.breakers.open_names() == ["retrieval.embedding"]


async def test_a_hung_call_becomes_the_callers_error_and_counts() -> None:
    r = resilience(threshold=1)
    dep = r.dependency("retrieval.dense", LLMError, timeout_s=0.05)

    async def hang() -> None:
        await asyncio.sleep(10)

    with pytest.raises(LLMError, match=r"timed out after 0\.05 s"):
        await dep.call(hang)
    assert r.breakers.open_names() == ["retrieval.dense"]


async def test_injected_faults_flow_through_the_real_path() -> None:
    r = resilience(threshold=1)
    r.faults.set("retrieval.embedding")
    dep = r.dependency("retrieval.embedding", EmbeddingError, timeout_s=1)

    async def fine() -> str:
        return "ok"

    with pytest.raises(EmbeddingError) as info:
        await dep.call(fine)
    assert isinstance(info.value, InjectedFaultError)
    assert r.breakers.open_names() == ["retrieval.embedding"]
    r.faults.clear()
    r.breakers.reset()
    assert await dep.call(fine) == "ok"


async def test_timeout_fault_uses_the_dependencys_own_timeout() -> None:
    r = resilience()
    r.faults.set("mcp:timeout")
    dep = r.dependency("mcp", LLMError, timeout_s=0.05)

    async def fine() -> str:
        return "ok"

    t = time.perf_counter()
    with pytest.raises(LLMError, match="timed out"):
        await dep.call(fine)
    assert time.perf_counter() - t < 1


async def test_cancellation_is_not_a_failure() -> None:
    r = resilience(threshold=1)
    dep = r.dependency("mcp", LLMError, timeout_s=None)
    task = asyncio.create_task(dep.call(lambda: asyncio.sleep(10)))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert r.breakers.open_names() == []


async def test_disabled_resilience_passes_calls_straight_through() -> None:
    dep = Resilience.disabled().dependency("mcp", LLMError, timeout_s=None)
    for _ in range(5):
        with pytest.raises(ConnectionError):
            await dep.call(_raise_connection_error)
    assert dep.breaker is None


async def _raise_connection_error() -> None:
    raise ConnectionError


# --- turn deadline -----------------------------------------------------------------------------


async def test_deadline_budget_outside_and_inside_a_turn() -> None:
    assert deadline.remaining() is None
    assert deadline.has_time(1e9)
    with deadline.turn_deadline(10):
        left = deadline.remaining()
        assert left is not None
        assert 9 < left <= 10
        budget = deadline.budget(4)
        assert budget is not None
        assert 5 < budget <= 6
        assert deadline.has_time(5, reserve_s=4)
        assert not deadline.has_time(7, reserve_s=4)
    assert deadline.remaining() is None


async def test_nodes_see_the_turns_deadline_in_their_own_tasks() -> None:
    async def node() -> float | None:
        return deadline.remaining()

    with deadline.turn_deadline(30):
        left = await asyncio.create_task(node())  # tasks copy the context, as LangGraph's do
    assert left is not None
    assert left > 29


async def test_a_node_is_capped_to_keep_the_answer_reserve() -> None:
    async def slow(state: dict[str, int]) -> dict[str, int]:
        await asyncio.sleep(10)
        return state

    wrapped = resilient_node("research_agent", slow, faults=None, reserve_s=0.95)
    with deadline.turn_deadline(1.0):
        t = time.perf_counter()
        with pytest.raises(TurnBudgetError, match="turn budget"):
            await wrapped({"x": 1})
        assert time.perf_counter() - t < 0.5
    with deadline.turn_deadline(0.5), pytest.raises(TurnBudgetError, match="skipped"):
        await wrapped({"x": 1})  # nothing left above the reserve: not even started
    assert not is_transient(TurnBudgetError())  # the node retry policy must not retry it


async def test_node_wrapper_keeps_signature_and_injects_node_faults() -> None:
    import inspect

    class Node:
        async def __call__(self, state: dict[str, int], runtime: object) -> dict[str, int]:
            return {"seen": state["x"]}

    faults = FaultInjector()
    wrapped = resilient_node("tool_agent", Node(), faults=faults, reserve_s=None)
    assert list(inspect.signature(wrapped).parameters) == ["state", "runtime"]
    assert await wrapped({"x": 2}, runtime=None) == {"seen": 2}
    faults.set("node.tool_agent")
    with pytest.raises(InjectedFaultError):
        await wrapped({"x": 2}, runtime=None)
