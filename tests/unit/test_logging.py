from __future__ import annotations

import json
import logging

import pytest

from bank_assistant.config import Settings
from bank_assistant.logging_setup import (
    bind_context,
    clear_context,
    configure_logging,
    get_logger,
    redact_secrets,
)


def test_redacts_secret_keys_at_any_depth() -> None:
    event = {
        "event": "calling provider",
        "api_key": "AIza-secret",
        "request": {"headers": {"Authorization": "Bearer xyz"}, "query": "outages"},
        "items": [{"password": "p"}],
    }
    out = redact_secrets(None, "info", event)
    assert out["api_key"] == "***redacted***"
    assert out["request"]["headers"]["Authorization"] == "***redacted***"
    assert out["request"]["query"] == "outages"
    assert out["items"][0]["password"] == "***redacted***"


def test_json_logs_include_bound_context(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(Settings(_env_file=None, log_json=True))  # type: ignore[call-arg]
    try:
        bind_context(request_id="req-1", user_id="u-42")
        get_logger("test").info("retrieval_done", hits=5, token="leak-me")
        line = capsys.readouterr().out.strip().splitlines()[-1]
        record = json.loads(line)
        assert record["event"] == "retrieval_done"
        assert record["request_id"] == "req-1"
        assert record["hits"] == 5
        assert record["token"] == "***redacted***"
        assert record["level"] == "info"
    finally:
        clear_context()
        logging.getLogger().handlers.clear()
