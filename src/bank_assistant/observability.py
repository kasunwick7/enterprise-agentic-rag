"""LangSmith tracing setup.

The LangSmith SDK reads its configuration from environment variables only. Our settings come
from ``.env`` via pydantic-settings, which does *not* export them, so tracing must be switched
on explicitly here. Doing it in one place also makes "is tracing on?" a logged startup fact.

What gets traced: every graph run (``chat_turn``) with each node as a child run, every LLM call
(``llm:<slot>``, with model, prompt and token usage) and every retrieval (``hybrid_search``,
rendered as documents). Run metadata carries user id, role, thread id and prompt version, so
traces can be filtered per user or per prompt release.
"""

from __future__ import annotations

import os
from typing import Any

from bank_assistant.config import Settings
from bank_assistant.logging_setup import get_logger

log = get_logger(__name__)


def tracing_client(settings: Settings) -> Any | None:
    """A LangSmith client for attaching scores to traces, or None while tracing is off."""
    if not settings.langsmith_tracing or settings.langsmith_api_key is None:
        return None
    from langsmith import Client

    return Client(api_key=settings.langsmith_api_key.get_secret_value())


def configure_tracing(settings: Settings) -> bool:
    if not settings.langsmith_tracing or settings.langsmith_api_key is None:
        os.environ["LANGSMITH_TRACING"] = "false"
        log.info("tracing_disabled")
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    log.info("tracing_enabled", project=settings.langsmith_project)
    return True
