"""Run the API: ``uv run bank-api`` (http://127.0.0.1:8000/docs)."""

from __future__ import annotations

import uvicorn

from bank_assistant.aio import UVICORN_LOOP
from bank_assistant.api.app import create_app
from bank_assistant.config import get_settings
from bank_assistant.logging_setup import configure_logging


def main() -> None:
    settings = get_settings()
    configure_logging(settings)
    uvicorn.run(
        create_app(settings),
        host=settings.api.host,
        port=settings.api.port,
        log_config=None,  # keep our structlog configuration
        access_log=False,  # RequestContextMiddleware writes structured access logs
        timeout_graceful_shutdown=10,  # let open answer streams finish briefly on shutdown
        loop=UVICORN_LOOP,  # the Postgres driver needs the selector loop on Windows
    )


if __name__ == "__main__":
    main()
