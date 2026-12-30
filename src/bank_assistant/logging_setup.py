"""Structured logging with structlog.

Why structured logs: an agent run touches many components concurrently. Free-text log lines
can't be filtered or joined. JSON events with fixed keys (``request_id``, ``thread_id``,
``user_id``, ``event``) can be searched in any log platform and correlated with LangSmith
traces.

How it works:
- ``structlog.contextvars`` holds per-request context. Bind it once at the start of a request
  and every log line in that request, including inside async tasks, carries it. ContextVars are
  copied into each asyncio task, so concurrent requests don't mix their context.
- Standard-library loggers (uvicorn, httpx, langchain) are routed through the same processors,
  so *all* output has one format.
- A redaction processor masks secret-looking keys as a last line of defense. The first line is
  ``SecretStr`` in config.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Mapping
from typing import Any, cast

import structlog
from structlog.typing import EventDict, Processor, WrappedLogger

from bank_assistant.config import Settings

_SECRET_KEY = re.compile(r"(api[_-]?key|token|secret|password|authorization|cookie)", re.IGNORECASE)
_REDACTED = "***redacted***"
_NOISY_LOGGERS = (
    "httpx",
    "httpx2",
    "httpcore",
    "urllib3",
    "google_genai",
    "openai",
    "anthropic",
    "pinecone",
)


def _redact(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            k: _REDACTED if isinstance(k, str) and _SECRET_KEY.search(k) else _redact(v)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return type(value)(_redact(v) for v in value)
    return value


def redact_secrets(_: WrappedLogger, __: str, event_dict: EventDict) -> EventDict:
    """structlog processor: mask values whose key looks like a secret, at any nesting depth."""
    return cast(EventDict, _redact(event_dict))


def configure_logging(settings: Settings) -> None:
    """Configure structlog and the stdlib root logger. Call once at process start."""
    shared: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        redact_secrets,
        structlog.processors.StackInfoRenderer(),
    ]

    structlog.configure(
        processors=[*shared, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    renderer: Processor
    if settings.use_json_logs:
        final: list[Processor] = [structlog.processors.format_exc_info]
        renderer = structlog.processors.JSONRenderer()
    else:
        final = []
        renderer = structlog.dev.ConsoleRenderer()

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared,  # applied to records from plain stdlib loggers
        processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, *final, renderer],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(settings.log_level)

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    logger: structlog.stdlib.BoundLogger = structlog.stdlib.get_logger(name)
    return logger


def bind_context(**values: Any) -> None:
    """Attach key/values to every log line for the rest of the current request/task."""
    structlog.contextvars.bind_contextvars(**values)


def clear_context() -> None:
    structlog.contextvars.clear_contextvars()
