"""A model candidate behind a breaker, a hard timeout and fault injection (ADR 010).

Each candidate of a slot gets its own breaker (``llm.<slot>.primary``, ``llm.<slot>.fallback1``):
when the primary keeps failing (Gemini's free-tier 429s, an outage), its breaker opens and the
slot goes straight to its fallback instead of paying the primary's timeout and retries on
every call. Breakers are per slot, not per model, so one agent's failures do not pause the
others (failure isolation); the price is that each slot learns about a shared outage itself.

The wrapper is a plain ``Runnable`` that forwards ``config``, so LangSmith tracing and
LangGraph's token streaming (callbacks on the inner model) work exactly as before.
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import Runnable, RunnableConfig

from bank_assistant.resilience.guard import Dependency


class GuardedRunnable[In, Out](Runnable[In, Out]):
    def __init__(self, inner: Runnable[In, Out], dep: Dependency) -> None:
        self.inner = inner
        self.dep = dep

    @property
    def InputType(self) -> Any:
        return self.inner.InputType

    @property
    def OutputType(self) -> Any:
        return self.inner.OutputType

    def invoke(self, input: In, config: RunnableConfig | None = None, **kwargs: Any) -> Out:
        return self.inner.invoke(input, config, **kwargs)  # sync path: unused, unguarded

    async def ainvoke(
        self,
        input: In,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Out:
        return await self.dep.call(lambda: self.inner.ainvoke(input, config, **kwargs))
