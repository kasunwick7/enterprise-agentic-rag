from __future__ import annotations

import pytest

from bank_assistant.config import Settings


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Settings isolated from the developer's real .env and environment."""
    for var in ("GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LANGSMITH_TRACING"):
        monkeypatch.delenv(var, raising=False)
    return Settings(_env_file=None, google_api_key="test-google-key")  # type: ignore[arg-type]
