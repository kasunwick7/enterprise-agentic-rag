"""Actor tokens: how the assistant tells a backend service *who* a tool call is for.

The MCP server must enforce access itself (defence in depth: a bug or a prompt injection in
the agent must not be enough to reach data the user may not see). So every tool call carries
a short-lived JWT, signed with a secret shared only by the API and the MCP server:

    sub      the end user's id          role   their role (viewer/analyst/admin)
    aud      "helix-mcp"                iss    "helix-assistant"
    exp      60 seconds from now        req    the request id (ties audit logs to traces)
    approved digest of the exact tool call a human approved, if any: a hash of the tool name
             and its arguments, so an approval can't be reused for different arguments

It travels in the MCP request's ``_meta``, which the agent's code sets and the LLM never
sees or writes. HTTP headers are not used for identity: the MCP SDK itself warns that they are
client-supplied input.

Why not forward the user's Keycloak token? It is addressed to the API (``aud=helix-api``);
passing it on would let the MCP server, or anyone who stole it there, call the API as the
user. The MCP specification forbids this "token passthrough" for the same reason.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

import jwt

from bank_assistant.auth.principal import Principal, Role
from bank_assistant.errors import AuthenticationError

META_KEY = "helix/actor"
_AUDIENCE = "helix-mcp"
_ISSUER = "helix-assistant"
_ALGORITHM = "HS256"


@dataclass(frozen=True)
class Actor:
    user_id: str
    role: Role
    request_id: str
    approved: str | None  # approval_digest() of the call a human approved, if any

    def may_run(self, tool: str, arguments: dict[str, Any]) -> bool:
        """Only the exact call that was approved: same tool, same arguments."""
        return self.approved is not None and self.approved == approval_digest(tool, arguments)


def approval_digest(tool: str, arguments: dict[str, Any]) -> str:
    canonical = json.dumps({"tool": tool, "args": arguments}, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sign_actor(
    principal: Principal,
    secret: str,
    *,
    request_id: str,
    approved: str | None = None,
    ttl_s: int = 60,
) -> str:
    now = int(time.time())
    claims: dict[str, Any] = {
        "sub": principal.user_id,
        "role": principal.role.value,
        "req": request_id,
        "aud": _AUDIENCE,
        "iss": _ISSUER,
        "iat": now,
        "exp": now + ttl_s,
    }
    if approved:
        claims["approved"] = approved
    return jwt.encode(claims, secret, algorithm=_ALGORITHM)


def verify_actor(token: str, secret: str) -> Actor:
    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=[_ALGORITHM],
            audience=_AUDIENCE,
            issuer=_ISSUER,
            leeway=5,
            options={"require": ["sub", "role", "exp", "iat", "aud", "iss"]},
        )
        role = Role(claims["role"])
    except (jwt.InvalidTokenError, ValueError) as exc:
        raise AuthenticationError(f"invalid actor token: {exc}") from exc
    return Actor(
        user_id=str(claims["sub"]),
        role=role,
        request_id=str(claims.get("req", "")),
        approved=claims.get("approved"),
    )
