"""FastAPI dependencies: the service, the caller's identity, request checks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Literal

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from bank_assistant.api.schemas import ChatRequest
from bank_assistant.auth.principal import Permission, Principal
from bank_assistant.auth.providers import AuthProvider
from bank_assistant.errors import (
    AuthenticationError,
    AuthorizationError,
    ConflictError,
    DependencyError,
)
from bank_assistant.graph.service import ChatService

_bearer = HTTPBearer(auto_error=False, description="Access token")


def get_service(request: Request) -> ChatService:
    service: ChatService | None = getattr(request.app.state, "service", None)
    if service is None:
        raise DependencyError(
            "assistant not initialised", user_message="The assistant is starting."
        )
    return service


def get_auth(request: Request) -> AuthProvider:
    auth: AuthProvider = request.app.state.auth
    return auth


async def get_principal(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    auth: Annotated[AuthProvider, Depends(get_auth)],
) -> Principal:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AuthenticationError("missing bearer token")
    return await auth.authenticate(credentials.credentials)


def get_request_id(request: Request) -> str:
    return str(request.state.request_id)


ServiceDep = Annotated[ChatService, Depends(get_service)]
PrincipalDep = Annotated[Principal, Depends(get_principal)]
RequestIdDep = Annotated[str, Depends(get_request_id)]


def require(permission: Permission) -> Callable[[Principal], Principal]:
    """Route guard: ``principal: Annotated[Principal, Depends(require(Permission.X))]``.
    Authorization is decided from the role's policy (auth/principal.py), never in the route."""

    def check(principal: PrincipalDep) -> Principal:
        if not principal.can(permission):
            raise AuthorizationError(f"role {principal.role} lacks {permission}")
        return principal

    return check


class RateLimit:
    """Spend from the caller's token bucket (limits/ratelimit.py). Usable as a dependency:
    ``dependencies=[Depends(RateLimit("chat"))]``. The remaining budget is reported in
    ``X-RateLimit-*`` response headers (added by the middleware); a refusal is a 429 with
    ``Retry-After``."""

    def __init__(self, kind: Literal["chat", "read"]) -> None:
        self.kind = kind

    async def __call__(
        self, request: Request, principal: PrincipalDep, service: ServiceDep
    ) -> None:
        limits = service.settings.rate_limit
        cost = limits.chat_cost if self.kind == "chat" else limits.read_cost
        if cost <= 0:
            return
        decision = await service.check_rate(principal, cost)
        if decision is not None:
            request.state.rate_limit = decision


ChatPrincipalDep = Annotated[Principal, Depends(require(Permission.CHAT))]


async def checked_chat_request(
    body: ChatRequest, principal: ChatPrincipalDep, service: ServiceDep
) -> ChatRequest:
    """Validate a chat turn *before* the response starts.

    Once an SSE response has begun its status is already 200, so anything that should be a
    4xx (bad thread id, no permission, a turn already running) must fail here, in a
    dependency, while a proper problem response is still possible.
    """
    service.validate_turn(principal, body.thread_id, body.message)
    if await service.is_busy(principal, body.thread_id):
        raise ConflictError(
            f"turn in progress on {body.thread_id}",
            user_message="I'm still answering your previous message in this conversation.",
        )
    return body


ChatRequestDep = Annotated[ChatRequest, Depends(checked_chat_request)]
