from __future__ import annotations

import pytest
from pydantic import ValidationError

from bank_assistant.config import ModelSlot, ModelSpec, Settings, StructuredOutputMethod


def test_default_slots_use_free_tier_models(settings: Settings) -> None:
    assert settings.llm.router.model == "google_genai:gemini-3.5-flash-lite"
    assert settings.llm.synthesizer.name == "gemini-3.5-flash-lite"
    assert settings.llm.synthesizer.structured_output is StructuredOutputMethod.NATIVE
    gemma = settings.llm.fallbacks[ModelSlot.SYNTHESIZER][0]
    assert gemma.structured_output is StructuredOutputMethod.JSON_PROMPT


def test_chain_is_primary_then_fallbacks(settings: Settings) -> None:
    chain = settings.llm.chain_for(ModelSlot.SYNTHESIZER)
    assert [s.name for s in chain] == ["gemini-3.5-flash-lite", "gemma-4-31b-it"]
    # Planner and guard fail over to Gemma too; the worker (tool calling) has no backup,
    # because Gemma's tool calls through the Gemini API are unreliable (ADR 003).
    assert [s.name for s in settings.llm.chain_for(ModelSlot.ROUTER)] == [
        "gemini-3.5-flash-lite",
        "gemma-4-31b-it",
    ]
    assert settings.llm.chain_for(ModelSlot.WORKER) == [settings.llm.worker]
    # Saving notes needs no tool calls, and both models must fit in its time limit.
    chain = settings.llm.chain_for(ModelSlot.MEMORY)
    assert len(chain) == 2
    assert sum(s.timeout_s for s in chain) < settings.memory.long_term.save_timeout_s


def test_nested_env_var_switches_one_slot_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM__SYNTHESIZER__MODEL", "openai:gpt-test")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.llm.synthesizer.provider == "openai"
    # Other slots keep their defaults.
    assert s.llm.router.provider == "google_genai"


@pytest.mark.parametrize("bad", ["gemini", ":model", "provider:", ""])
def test_model_string_must_be_provider_colon_name(bad: str) -> None:
    with pytest.raises(ValidationError):
        ModelSpec(model=bad)


def test_a_deadline_gemini_rejects_is_refused_at_startup() -> None:
    with pytest.raises(ValidationError, match="at least 10"):
        ModelSpec(model="google_genai:gemini-3.5-flash-lite", timeout_s=8)
    assert ModelSpec(model="openai:gpt-test", timeout_s=8).timeout_s == 8


def test_secrets_never_appear_in_repr(settings: Settings) -> None:
    assert "test-google-key" not in repr(settings)
    assert "test-google-key" not in str(settings.model_dump())


def test_tracing_requires_langsmith_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    with pytest.raises(ValidationError, match="LANGSMITH_API_KEY"):
        Settings(_env_file=None, langsmith_tracing=True)  # type: ignore[call-arg]


def test_json_logs_default_to_prod_only() -> None:
    prod = Settings(_env_file=None, environment="prod", auth={"provider": "keycloak"})  # type: ignore[call-arg]
    assert prod.use_json_logs
    assert not Settings(_env_file=None, environment="dev").use_json_logs  # type: ignore[call-arg]


def test_hard_coded_users_are_refused_in_production() -> None:
    with pytest.raises(ValidationError, match="static auth provider"):
        Settings(_env_file=None, environment="prod")  # type: ignore[call-arg]


def test_backends_need_their_urls() -> None:
    with pytest.raises(ValidationError, match="MEMORY__POSTGRES_URL"):
        Settings(_env_file=None, memory={"checkpointer": "postgres"})  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="REDIS__URL"):
        Settings(_env_file=None, rate_limit={"backend": "redis"})  # type: ignore[call-arg]
    one_role = {"buckets": {"viewer": {"capacity": 5, "per_minute": 5}}}
    with pytest.raises(ValidationError, match="missing roles"):
        Settings(_env_file=None, rate_limit=one_role)  # type: ignore[call-arg]


def test_keycloak_urls() -> None:
    kc = Settings(_env_file=None).auth.keycloak  # type: ignore[call-arg]
    assert kc.issuer == "http://localhost:8080/realms/helix"
    assert kc.jwks_url == "http://localhost:8080/realms/helix/protocol/openid-connect/certs"
    inside = kc.model_copy(update={"internal_url": "http://keycloak:8080"})
    assert inside.issuer == kc.issuer  # tokens keep the public issuer
    assert inside.jwks_url.startswith("http://keycloak:8080/")
