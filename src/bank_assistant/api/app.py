"""FastAPI application factory.

``create_app`` takes its collaborators as arguments (settings, how to open the assistant, the
auth provider) so tests build the real app around fakes, with no monkeypatching.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from bank_assistant import __version__
from bank_assistant.api.errors import install_error_handlers
from bank_assistant.api.middleware import RequestContextMiddleware
from bank_assistant.api.routes import health, v1
from bank_assistant.auth.providers import AuthProvider, build_auth_provider
from bank_assistant.config import Environment, Settings, get_settings
from bank_assistant.graph.assistant import open_assistant
from bank_assistant.graph.service import ChatService
from bank_assistant.logging_setup import get_logger

log = get_logger(__name__)

AssistantFactory = Callable[[Settings], AbstractAsyncContextManager[ChatService]]


def create_app(
    settings: Settings | None = None,
    *,
    assistant_factory: AssistantFactory = open_assistant,
    auth_provider: AuthProvider | None = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.auth = auth_provider or build_auth_provider(cfg.auth)
        app.state.service = None
        try:
            async with assistant_factory(cfg) as service:
                app.state.service = service
                log.info("api_ready", environment=cfg.environment.value, auth=cfg.auth.provider)
                yield
                app.state.service = None
        finally:
            await app.state.auth.aclose()
        log.info("api_stopped")

    public_docs = cfg.environment is not Environment.PROD
    app = FastAPI(
        title=f"{cfg.bank_name} Assistant API",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if public_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if public_docs else None,
    )
    if cfg.api.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.api.cors_origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        )
    app.add_middleware(RequestContextMiddleware, max_body_bytes=cfg.api.max_body_bytes)
    install_error_handlers(app)
    app.include_router(health)
    app.include_router(v1)
    return app
