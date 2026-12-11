"""Authentication providers: turn a bearer token into a ``Principal`` (ADR 008).

``AuthProvider`` is the port. ``StaticTokenAuth`` serves hard-coded users for development and
tests; the Keycloak (OIDC/JWT) adapter arrives in Phase 5 behind the same interface, so routes
never change.
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Protocol

from bank_assistant.auth.principal import Principal, Role
from bank_assistant.config import AuthSettings, StaticUser
from bank_assistant.errors import AuthenticationError, ConfigurationError
from bank_assistant.knowledge.models import Department


class AuthProvider(Protocol):
    async def authenticate(self, token: str) -> Principal: ...


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()


class StaticTokenAuth:
    """Hard-coded users with fixed tokens.

    Tokens are compared as SHA-256 digests with ``hmac.compare_digest`` (constant time), so
    response timing does not reveal how much of a guessed token was right.
    """

    def __init__(self, users: list[StaticUser]) -> None:
        self._users: list[tuple[bytes, Principal]] = [
            (_digest(u.token.get_secret_value()), _principal(u)) for u in users
        ]

    async def authenticate(self, token: str) -> Principal:
        presented = _digest(token)
        match: Principal | None = None
        for digest, principal in self._users:  # no early exit: constant work per request
            if hmac.compare_digest(presented, digest):
                match = principal
        if match is None:
            raise AuthenticationError("unknown token")
        return match


def _principal(u: StaticUser) -> Principal:
    return Principal(
        user_id=u.user_id,
        username=u.username,
        role=Role(u.role),
        display_name=u.display_name,
        department=Department(u.department) if u.department else None,
    )


def build_auth_provider(settings: AuthSettings) -> AuthProvider:
    if settings.provider == "static":
        return StaticTokenAuth(settings.static_users)
    raise ConfigurationError("the keycloak auth provider is added in Phase 5")
