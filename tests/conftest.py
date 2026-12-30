from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Mapping

import pytest

from bank_assistant import aio
from bank_assistant.config import Settings, get_settings


def pytest_asyncio_loop_factories(
    config: pytest.Config, item: pytest.Item
) -> Mapping[str, Callable[[], asyncio.AbstractEventLoop]]:
    """Run async tests on the event loop our entry points use (aio.py): on Windows the
    selector loop, because the Postgres driver cannot use the default Proactor loop."""
    return {"asyncio": aio.loop_factory() or asyncio.new_event_loop}


@pytest.fixture
def static_app_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """For code that calls ``get_settings()`` (the Streamlit script): ignore the developer's
    infra/.env, which switches the app to Keycloak/Postgres/Redis. Environment variables win
    over .env files."""
    overrides = {
        "AUTH__PROVIDER": "static",
        "MEMORY__CHECKPOINTER": "memory",
        "RATE_LIMIT__BACKEND": "memory",
    }
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Settings isolated from the developer's real .env and environment."""
    for var in ("GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LANGSMITH_TRACING"):
        monkeypatch.delenv(var, raising=False)
    return Settings(_env_file=None, google_api_key="test-google-key")  # type: ignore[arg-type]
