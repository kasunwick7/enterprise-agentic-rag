"""Which LLM providers we support and how to construct each one.

LangChain's ``init_chat_model`` builds any provider's chat model from a name, but every provider
spells its constructor arguments differently: Google calls the timeout ``request_timeout`` and
the retry count ``retries``, Ollama has no API key at all, and so on. This registry is the one
place that knows those spellings, so the rest of the code works with our neutral
:class:`ModelSpec`.

Adding a provider = one entry here + an optional dependency in ``pyproject.toml``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import SecretStr

from bank_assistant.config import ModelSpec, Settings
from bank_assistant.errors import ConfigurationError

KwargsBuilder = Callable[[ModelSpec, Settings], dict[str, Any]]


def _require_key(settings: Settings, attr: str, provider: str) -> str:
    secret: SecretStr | None = getattr(settings, attr)
    if secret is None or not secret.get_secret_value().strip():
        raise ConfigurationError(f"provider '{provider}' needs {attr.upper()} to be set")
    return secret.get_secret_value()


def _google(spec: ModelSpec, s: Settings) -> dict[str, Any]:
    return {
        "api_key": _require_key(s, "google_api_key", "google_genai"),
        "request_timeout": spec.timeout_s,
        "retries": spec.max_retries,
        "max_tokens": spec.max_tokens,
    }


def _openai(spec: ModelSpec, s: Settings) -> dict[str, Any]:
    return {
        "api_key": _require_key(s, "openai_api_key", "openai"),
        "timeout": spec.timeout_s,
        "max_retries": spec.max_retries,
        "max_tokens": spec.max_tokens,
    }


def _anthropic(spec: ModelSpec, s: Settings) -> dict[str, Any]:
    return {
        "api_key": _require_key(s, "anthropic_api_key", "anthropic"),
        "timeout": spec.timeout_s,
        "max_retries": spec.max_retries,
        # Anthropic requires max_tokens; pick a sane default when unset.
        "max_tokens": spec.max_tokens or 4096,
    }


def _ollama(spec: ModelSpec, s: Settings) -> dict[str, Any]:
    # Local open-source models: no key, no SDK-level retries.
    return {
        "base_url": s.ollama_base_url,
        "num_predict": spec.max_tokens,
        "client_kwargs": {"timeout": spec.timeout_s},
    }


@dataclass(frozen=True)
class ProviderInfo:
    module: str  # import name of the LangChain integration package
    extra: str | None  # `uv sync --extra <extra>` installs it; None = core dependency
    build_kwargs: KwargsBuilder

    def kwargs(self, spec: ModelSpec, settings: Settings) -> dict[str, Any]:
        # Drop unset values so the provider's own defaults apply.
        return {k: v for k, v in self.build_kwargs(spec, settings).items() if v is not None}


PROVIDERS: dict[str, ProviderInfo] = {
    "google_genai": ProviderInfo("langchain_google_genai", None, _google),
    "openai": ProviderInfo("langchain_openai", "openai", _openai),
    "anthropic": ProviderInfo("langchain_anthropic", "anthropic", _anthropic),
    "ollama": ProviderInfo("langchain_ollama", "ollama", _ollama),
}


def provider_info(provider: str) -> ProviderInfo:
    try:
        return PROVIDERS[provider]
    except KeyError:
        supported = ", ".join(sorted(PROVIDERS))
        raise ConfigurationError(
            f"unknown LLM provider '{provider}'; supported: {supported}"
        ) from None
