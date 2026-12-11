from __future__ import annotations

import importlib.util

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from bank_assistant.config import ModelSlot, ModelSpec, Settings, StructuredOutputMethod
from bank_assistant.errors import ConfigurationError, LLMError
from bank_assistant.llm import LLMFactory, ModelCandidate, ModelHandle, build_chat_model
from tests.fakes import ScriptedChatModel


class Answer(BaseModel):
    text: str


# --- build_chat_model ---------------------------------------------------------------------------


def test_builds_google_model_with_mapped_arguments(settings: Settings) -> None:
    spec = ModelSpec(model="google_genai:gemini-3.5-flash-lite", timeout_s=12, max_retries=2)
    model = build_chat_model(spec, settings)
    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.timeout == 12
    assert model.max_retries == 2


def test_unknown_provider_is_a_configuration_error(settings: Settings) -> None:
    with pytest.raises(ConfigurationError, match="supported"):
        build_chat_model(ModelSpec(model="acme:llm-1"), settings)


def test_missing_api_key_is_a_configuration_error(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pretend the optional package is installed, so the key check is what fails.
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        build_chat_model(ModelSpec(model="openai:gpt-test"), settings)


def test_missing_integration_package_explains_the_fix(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(ConfigurationError, match="uv sync --extra anthropic"):
        build_chat_model(ModelSpec(model="anthropic:claude-test"), settings)


# --- ModelHandle fallbacks -----------------------------------------------------------------------


def _handle(*models: ScriptedChatModel, method: StructuredOutputMethod) -> ModelHandle:
    return ModelHandle(
        ModelSlot.SYNTHESIZER,
        [
            ModelCandidate(ModelSpec(model=f"fake:m{i}", structured_output=method), m)
            for i, m in enumerate(models)
        ],
    )


async def test_chat_falls_back_when_primary_fails() -> None:
    primary = ScriptedChatModel(replies=[LLMError("quota exhausted")])
    backup = ScriptedChatModel(replies=["hello from backup"])
    reply = (
        await _handle(primary, backup, method=StructuredOutputMethod.NATIVE).chat().ainvoke("hi")
    )
    assert reply.text == "hello from backup"


async def test_structured_output_applies_schema_to_every_candidate() -> None:
    primary = ScriptedChatModel(replies=[LLMError("down")])
    backup = ScriptedChatModel(replies=['{"text": "grounded answer"}'])
    runnable = _handle(primary, backup, method=StructuredOutputMethod.JSON_PROMPT).structured(
        Answer
    )
    assert await runnable.ainvoke("q") == Answer(text="grounded answer")


def test_tools_are_bound_to_every_candidate() -> None:
    @tool
    def knowledge_search(query: str) -> str:
        """Search documents."""
        return query

    primary, backup = ScriptedChatModel(), ScriptedChatModel()
    _handle(primary, backup, method=StructuredOutputMethod.NATIVE).with_tools([knowledge_search])
    assert primary.bound_tools == [knowledge_search]
    assert backup.bound_tools == [knowledge_search]


# --- LLMFactory ----------------------------------------------------------------------------------


def test_factory_builds_slot_chain_once_and_caches(settings: Settings) -> None:
    built: list[str] = []

    def fake_builder(spec: ModelSpec, _: Settings) -> BaseChatModel:
        built.append(spec.model)
        return ScriptedChatModel()

    factory = LLMFactory(settings, builder=fake_builder)
    handle = factory.for_slot(ModelSlot.SYNTHESIZER)
    assert factory.for_slot(ModelSlot.SYNTHESIZER) is handle
    assert built == ["google_genai:gemma-4-31b-it", "google_genai:gemini-3.5-flash-lite"]


def test_validate_all_fails_fast_on_bad_config(settings: Settings) -> None:
    broken = settings.model_copy(update={"google_api_key": None})
    with pytest.raises(ConfigurationError, match="GOOGLE_API_KEY"):
        LLMFactory(broken).validate_all()
