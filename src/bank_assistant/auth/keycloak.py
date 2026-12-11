"""Keycloak adapter for ``AuthProvider``: validate an OIDC access token locally (ADR 008).

The API never calls Keycloak per request. An access token is a JWT signed by Keycloak's private
key; we verify the signature with Keycloak's public keys (the JWKS), fetched once and cached.
Then we check the claims that make the token valid *for us*:

* ``iss``  issued by our realm (not another realm or another Keycloak)
* ``aud``  addressed to this API (a token minted for another service is rejected)
* ``typ``  an access token, not an ID or refresh token
* ``exp`` / ``nbf`` / ``iat``  inside its lifetime, with a little clock-skew leeway
* the signing algorithm is on our allow-list, so ``alg: none`` and HS256-with-the-public-key
  tricks fail before any verification runs

Key rotation: tokens name their key (``kid``). An unknown ``kid`` triggers a JWKS refresh, rate
limited so a flood of forged tokens cannot turn into a flood of requests to Keycloak. If
Keycloak is down, tokens signed by keys we already hold keep working.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
import jwt
from jwt import PyJWK, PyJWKSet

from bank_assistant.auth.principal import Principal, Role
from bank_assistant.config import KeycloakSettings
from bank_assistant.errors import AuthenticationError, AuthorizationError, DependencyError
from bank_assistant.knowledge.models import Department
from bank_assistant.logging_setup import get_logger

log = get_logger(__name__)

# Highest first: a user holding several assistant roles acts with the most privileged one.
_ROLE_ORDER = (Role.ADMIN, Role.ANALYST, Role.VIEWER)
_REQUIRED_CLAIMS = ["exp", "iat", "iss", "aud", "sub"]


class IdentityProviderError(DependencyError):
    code = "identity_provider_unavailable"
    default_user_message = "Sign-in is temporarily unavailable. Please try again shortly."


def principal_from_claims(claims: dict[str, Any]) -> Principal:
    """Map a verified token to our Principal. A user with no assistant role is refused (403):
    they proved who they are, but the bank has not granted them the assistant."""
    roles = set((claims.get("realm_access") or {}).get("roles") or [])
    role = next((r for r in _ROLE_ORDER if r.value in roles), None)
    username = str(claims.get("preferred_username") or claims["sub"])
    if role is None:
        raise AuthorizationError(
            f"user {username} has no assistant role",
            user_message="Your account has no access to the assistant. Ask an administrator.",
        )
    raw_department = claims.get("department")
    try:
        department = Department(raw_department) if raw_department else None
    except ValueError:
        department = None  # an unknown value must not lock the user out
    return Principal(
        user_id=str(claims["sub"]),
        username=username,
        role=role,
        display_name=str(claims.get("name") or username),
        department=department,
    )


class KeycloakJWTAuth:
    def __init__(self, settings: KeycloakSettings, http: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._http = http or httpx.AsyncClient(timeout=settings.timeout_s)
        self._keys: dict[str, PyJWK] = {}
        self._fetched_at = 0.0  # monotonic time of the last successful JWKS fetch
        self._attempted_at = float("-inf")  # last attempt, successful or not
        self._lock = asyncio.Lock()

    async def authenticate(self, token: str) -> Principal:
        try:
            header = jwt.get_unverified_header(token)
        except jwt.InvalidTokenError as exc:
            raise AuthenticationError(f"malformed token: {exc}") from exc
        algorithm, kid = header.get("alg"), header.get("kid")
        if algorithm not in self.settings.algorithms or not isinstance(kid, str):
            raise AuthenticationError(f"token algorithm {algorithm!r} or key id not accepted")
        key = await self._signing_key(kid)
        try:
            claims: dict[str, Any] = jwt.decode(
                token,
                key=key.key,
                algorithms=self.settings.algorithms,
                audience=self.settings.audience,
                issuer=self.settings.issuer,
                leeway=self.settings.leeway_s,
                options={"require": _REQUIRED_CLAIMS},
            )
        except jwt.ExpiredSignatureError as exc:
            raise AuthenticationError(
                "token expired", user_message="Your session has expired. Please sign in again."
            ) from exc
        except jwt.InvalidTokenError as exc:
            raise AuthenticationError(f"invalid token: {exc}") from exc
        if claims.get("typ") != "Bearer":
            raise AuthenticationError(f"not an access token (typ={claims.get('typ')!r})")
        return principal_from_claims(claims)

    async def health(self) -> str:
        await self._refresh(force=not self._keys)
        return "ok" if self._keys else "no signing keys"

    async def aclose(self) -> None:
        await self._http.aclose()

    # --- keys ---------------------------------------------------------------------------------

    async def _signing_key(self, kid: str) -> PyJWK:
        stale = time.monotonic() - self._fetched_at > self.settings.jwks_ttl_s
        if kid not in self._keys or stale:
            await self._refresh(force=kid not in self._keys)
        if not self._keys:
            raise IdentityProviderError("no signing keys loaded")
        key = self._keys.get(kid)
        if key is None:
            raise AuthenticationError(f"unknown signing key {kid!r}")
        return key

    async def _refresh(self, *, force: bool) -> None:
        async with self._lock:  # one fetch at a time; the others reuse its result
            now = time.monotonic()
            if now - self._attempted_at < self.settings.jwks_min_refresh_s:
                return  # fetched (or failed) moments ago
            if not force and now - self._fetched_at <= self.settings.jwks_ttl_s:
                return
            self._attempted_at = now
            try:
                response = await self._http.get(self.settings.jwks_url)
                response.raise_for_status()
                keys = PyJWKSet.from_dict(response.json()).keys
            except (httpx.HTTPError, ValueError, jwt.PyJWKSetError) as exc:
                log.warning("jwks_refresh_failed", url=self.settings.jwks_url, error=str(exc))
                if not self._keys:
                    raise IdentityProviderError(f"cannot load signing keys: {exc}") from exc
                return  # keep serving with the keys we have
            self._keys = {k.key_id: k for k in keys if k.key_id and k.public_key_use != "enc"}
            self._fetched_at = now
            log.info("jwks_refreshed", keys=len(self._keys))
