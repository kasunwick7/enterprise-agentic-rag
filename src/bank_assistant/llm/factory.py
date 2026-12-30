"""Build chat models per *slot* with fallbacks (ADR 003).

The fallback trap
-----------------
LangChain's ``model.with_fallbacks([backup])`` returns a ``RunnableWithFallbacks``. That wrapper
is a plain Runnable: it has **no** ``bind_tools`` or ``with_structured_output``. If you add
fallbacks first and then try to bind tools, you either get an AttributeError or, worse, bind to
the primary only and lose the fallback silently.

So :class:`ModelHandle` keeps the raw candidate models and, for each use, first transforms
*every* candidate (bind tools / attach a schema with that model's own structured-output
strategy), then chains the results with ``with_fallbacks``.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from bank_assistant.config import ModelSlot, ModelSpec, Settings
from bank_assistant.errors import ConfigurationError, LLMError
from bank_assistant.llm.guarded import GuardedRunnable
from bank_assistant.llm.registry import provider_info
from bank_assistant.llm.structured import structured_runnable
from bank_assistant.resilience.guard import Resilience

ModelBuilder = Callable[[ModelSpec, Settings], BaseChatModel]


def build_chat_model(spec: ModelSpec, settings: Settings) -> BaseChatModel:
    """Construct one chat model. Fails fast with a ``ConfigurationError`` explaining the fix."""
    info = provider_info(spec.provider)
    if importlib.util.find_spec(info.module) is None:
        hint = f"`uv sync --extra {info.extra}`" if info.extra else "`uv sync`"
        raise ConfigurationError(
            f"provider '{spec.provider}' needs package '{info.module}'; install it with {hint}"
        )
    kwargs = info.kwargs(spec, settings)
    if spec.temperature is not None:
        kwargs["temperature"] = spec.temperature
    model = init_chat_model(spec.name, model_provider=spec.provider, **kwargs)
    if not isinstance(model, BaseChatModel):  # only happens with configurable_fields
        raise ConfigurationError(f"unexpected model type for {spec.model}: {type(model)!r}")
    return model


@dataclass(frozen=True)
class ModelCandidate:
    spec: ModelSpec
    model: BaseChatModel
    name: str = ""  # "llm.<slot>.primary" / "llm.<slot>.fallback1": breaker and fault target


class ModelHandle:
    """All the ways an agent can use a slot's models, each with fallbacks applied correctly."""

    def __init__(
        self,
        slot: ModelSlot,
        candidates: Sequence[ModelCandidate],
        resilience: Resilience | None = None,
    ) -> None:
        if not candidates:
            raise ConfigurationError(f"slot '{slot}' has no models configured")
        self.slot = slot
        self.candidates = tuple(candidates)
        self.resilience = resilience

    def _guard[OutT](
        self,
        candidate: ModelCandidate,
        runnable: Runnable[LanguageModelInput, OutT],
        calls: int = 1,
    ) -> Runnable[LanguageModelInput, OutT]:
        """Breaker + hard timeout around one candidate (``calls``: repair attempts included)."""
        if self.resilience is None:
            return runnable
        spec = candidate.spec
        # The SDK's own timeout applies per attempt; this bounds all attempts together.
        bound = spec.timeout_s * (1 + spec.max_retries) * calls + 5.0
        dep = self.resilience.dependency(
            candidate.name,
            LLMError,
            timeout_s=bound,
            label=f"{self.slot.value} model {spec.name}",
        )
        return GuardedRunnable(runnable, dep)

    @property
    def primary(self) -> ModelSpec:
        return self.candidates[0].spec

    def _chain[OutT](
        self, runnables: list[Runnable[LanguageModelInput, OutT]]
    ) -> Runnable[LanguageModelInput, OutT]:
        first, *rest = runnables
        chained = first.with_fallbacks(rest) if rest else first
        # Name and tag the run so LangSmith shows "llm:router" instead of an anonymous chain.
        return chained.with_config(
            run_name=f"llm:{self.slot.value}",
            tags=[f"slot:{self.slot.value}"],
            metadata={"llm_slot": self.slot.value, "primary_model": self.primary.model},
        )

    def chat(self) -> Runnable[LanguageModelInput, BaseMessage]:
        """Free-text chat (supports ``astream`` for token streaming)."""
        return self._chain([self._guard(c, c.model) for c in self.candidates])

    def structured[T: BaseModel](
        self, schema: type[T], *, max_repairs: int = 1
    ) -> Runnable[LanguageModelInput, T]:
        """Return ``schema`` instances, using each model's own structured-output strategy."""
        return self._chain(
            [
                self._guard(
                    c,
                    structured_runnable(
                        c.model, c.spec.structured_output, schema, max_repairs=max_repairs
                    ),
                    calls=1 + max_repairs,
                )
                for c in self.candidates
            ]
        )

    def with_tools(self, tools: Sequence[Any]) -> Runnable[LanguageModelInput, BaseMessage]:
        """Chat model that may answer with tool calls. Tools are bound to every candidate."""
        return self._chain([self._guard(c, c.model.bind_tools(tools)) for c in self.candidates])


class LLMFactory:
    """Creates and caches one :class:`ModelHandle` per slot."""

    def __init__(
        self,
        settings: Settings,
        builder: ModelBuilder = build_chat_model,
        *,
        resilience: Resilience | None = None,
    ) -> None:
        self._settings = settings
        self._builder = builder
        self.resilience = resilience
        self._handles: dict[ModelSlot, ModelHandle] = {}

    def for_slot(self, slot: ModelSlot) -> ModelHandle:
        if slot not in self._handles:
            candidates = [
                ModelCandidate(
                    spec,
                    self._builder(spec, self._settings),
                    f"llm.{slot.value}." + ("primary" if i == 0 else f"fallback{i}"),
                )
                for i, spec in enumerate(self._settings.llm.chain_for(slot))
            ]
            self._handles[slot] = ModelHandle(slot, candidates, self.resilience)
        return self._handles[slot]

    def validate_all(self) -> None:
        """Build every slot now so misconfiguration fails at startup, not mid-conversation."""
        for slot in ModelSlot:
            self.for_slot(slot)
