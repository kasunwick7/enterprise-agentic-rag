"""FastAPI dependencies: the service, the caller's identity, request checks."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from bank_assistant.api.schemas import ChatRequest
from bank_assistant.auth.principal import Principal
from bank_assistant.auth.providers import AuthProvider
from bank_assistant.errors import AuthenticationError, ConflictError, DependencyError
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


def checked_chat_request(
    body: ChatRequest, principal: PrincipalDep, service: ServiceDep
) -> ChatRequest:
    """Validate a chat turn *before* the response starts.

    Once an SSE response has begun its status is already 200, so anything that should be a
    4xx (bad thread id, no permission, a turn already running) must fail here, in a
    dependency, while a proper problem response is still possible.
    """
    service.validate_turn(principal, body.thread_id, body.message)
    if service.is_busy(principal, body.thread_id):
        raise ConflictError(
            f"turn in progress on {body.thread_id}",
            user_message="I'm still answering your previous message in this conversation.",
        )
    return body


ChatRequestDep = Annotated[ChatRequest, Depends(checked_chat_request)]
