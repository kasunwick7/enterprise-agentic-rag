"""Keycloak access-token validation, against locally generated keys and a fake JWKS endpoint."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from bank_assistant.auth.keycloak import IdentityProviderError, KeycloakJWTAuth
from bank_assistant.auth.principal import Role
from bank_assistant.config import KeycloakSettings
from bank_assistant.errors import AuthenticationError, AuthorizationError
from bank_assistant.knowledge.models import Department

SETTINGS = KeycloakSettings(jwks_min_refresh_s=30.0)
ISSUER = SETTINGS.issuer


class FakeKeycloak:
    """Signs tokens and serves its public keys; keys can be rotated, the endpoint broken."""

    def __init__(self) -> None:
        self.keys: dict[str, rsa.RSAPrivateKey] = {}
        self.jwks_calls = 0
        self.down = False
        self.rotate()

    def rotate(self) -> str:
        kid = f"key-{len(self.keys) + 1}"
        self.keys[kid] = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.kid = kid
        return kid

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.jwks_calls += 1
        if self.down:
            return httpx.Response(503)
        keys = []
        for kid, key in self.keys.items():
            jwk: dict[str, Any] = RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
            keys.append({**jwk, "kid": kid, "use": "sig", "alg": "RS256"})
        return httpx.Response(200, json={"keys": keys})

    def token(
        self, *, kid: str | None = None, headers: dict[str, Any] | None = None, **claims: Any
    ) -> str:
        now = int(time.time())
        payload = {
            "iss": ISSUER,
            "aud": ["helix-api", "account"],
            "sub": "u-123",
            "typ": "Bearer",
            "iat": now,
            "exp": now + 300,
            "preferred_username": "ruwan.silva",
            "name": "Ruwan Silva",
            "department": "payments",
            "realm_access": {"roles": ["default-roles-helix", "analyst"]},
            **claims,
        }
        kid = kid or self.kid
        return jwt.encode(
            payload, self.keys[kid], algorithm="RS256", headers={"kid": kid, **(headers or {})}
        )


@pytest.fixture
def kc() -> FakeKeycloak:
    return FakeKeycloak()


def make_auth(kc: FakeKeycloak, settings: KeycloakSettings = SETTINGS) -> KeycloakJWTAuth:
    return KeycloakJWTAuth(
        settings, http=httpx.AsyncClient(transport=httpx.MockTransport(kc.handler))
    )


async def test_valid_token_becomes_a_principal(kc: FakeKeycloak) -> None:
    principal = await make_auth(kc).authenticate(kc.token())
    assert principal.user_id == "u-123"
    assert principal.username == "ruwan.silva"
    assert principal.display_name == "Ruwan Silva"
    assert principal.role is Role.ANALYST
    assert principal.department is Department.PAYMENTS


async def test_the_highest_role_wins_and_unknown_departments_are_ignored(kc: FakeKeycloak) -> None:
    token = kc.token(realm_access={"roles": ["viewer", "admin"]}, department="treasury")
    principal = await make_auth(kc).authenticate(token)
    assert principal.role is Role.ADMIN
    assert principal.department is None


async def test_a_user_without_an_assistant_role_is_forbidden(kc: FakeKeycloak) -> None:
    with pytest.raises(AuthorizationError):
        await make_auth(kc).authenticate(kc.token(realm_access={"roles": ["default-roles-helix"]}))


@pytest.mark.parametrize(
    ("claims", "reason"),
    [
        ({"aud": "some-other-service"}, "Audience"),
        ({"iss": "http://localhost:8080/realms/master"}, "issuer"),
        ({"typ": "ID"}, "not an access token"),
        ({"exp": int(time.time()) - 120}, "expired"),
        ({"iat": None}, "iat"),
    ],
)
async def test_tokens_not_meant_for_us_are_rejected(
    kc: FakeKeycloak, claims: dict[str, Any], reason: str
) -> None:
    token = kc.token(**claims)
    if claims.get("iat", 0) is None:  # drop the claim entirely
        payload = jwt.decode(token, options={"verify_signature": False})
        payload.pop("iat")
        token = jwt.encode(payload, kc.keys[kc.kid], algorithm="RS256", headers={"kid": kc.kid})
    with pytest.raises(AuthenticationError) as info:
        await make_auth(kc).authenticate(token)
    assert reason.lower() in info.value.detail.lower()


async def test_expired_tokens_get_a_session_expired_message(kc: FakeKeycloak) -> None:
    with pytest.raises(AuthenticationError) as info:
        await make_auth(kc).authenticate(kc.token(exp=int(time.time()) - 120))
    assert "expired" in info.value.user_message


async def test_small_clock_skew_is_tolerated(kc: FakeKeycloak) -> None:
    await make_auth(kc).authenticate(kc.token(exp=int(time.time()) - 5))  # within the leeway


async def test_tampered_and_unsigned_tokens_are_rejected(kc: FakeKeycloak) -> None:
    auth = make_auth(kc)
    header, _payload, signature = kc.token().split(".")
    forged = jwt.encode({"sub": "x"}, kc.keys[kc.kid], algorithm="RS256", headers={"kid": kc.kid})
    with pytest.raises(AuthenticationError, match="Signature"):
        await auth.authenticate(f"{header}.{forged.split('.')[1]}.{signature}")
    unsigned = jwt.encode(
        {"sub": "x", "iss": ISSUER}, None, algorithm="none", headers={"kid": kc.kid}
    )
    with pytest.raises(AuthenticationError, match="algorithm"):
        await auth.authenticate(unsigned)
    hmac_token = jwt.encode(
        {"sub": "x"},
        "a-shared-secret-of-32-bytes-long!",
        algorithm="HS256",
        headers={"kid": kc.kid},
    )
    with pytest.raises(AuthenticationError, match="algorithm"):
        await auth.authenticate(hmac_token)
    with pytest.raises(AuthenticationError, match="malformed"):
        await auth.authenticate("not-a-jwt")


async def test_signing_keys_are_cached(kc: FakeKeycloak) -> None:
    auth = make_auth(kc)
    for _ in range(5):
        await auth.authenticate(kc.token())
    assert kc.jwks_calls == 1


async def test_key_rotation_is_picked_up_but_unknown_keys_cannot_force_refetches(
    kc: FakeKeycloak,
) -> None:
    auth = make_auth(kc, KeycloakSettings(jwks_min_refresh_s=0))
    await auth.authenticate(kc.token())
    kc.rotate()
    await auth.authenticate(kc.token())  # new kid: one refresh, then accepted
    assert kc.jwks_calls == 2

    throttled = make_auth(kc)  # default: at most one refresh per 30 s
    await throttled.authenticate(kc.token())
    calls = kc.jwks_calls
    for i in range(10):
        with pytest.raises(AuthenticationError, match="unknown signing key"):
            await throttled.authenticate(kc.token(headers={"kid": f"made-up-{i}"}))
    assert kc.jwks_calls == calls  # a flood of forged key ids costs Keycloak nothing


async def test_keycloak_outage_before_any_keys_is_a_503(kc: FakeKeycloak) -> None:
    kc.down = True
    with pytest.raises(IdentityProviderError):
        await make_auth(kc).authenticate(kc.token())


async def test_keycloak_outage_after_startup_keeps_known_keys_working(kc: FakeKeycloak) -> None:
    auth = make_auth(kc, KeycloakSettings(jwks_ttl_s=0.001, jwks_min_refresh_s=0))
    await auth.authenticate(kc.token())
    kc.down = True
    await asyncio.sleep(
        0.01
    )  # the cache is now stale, so the next call tries (and fails) to refresh
    assert (await auth.authenticate(kc.token())).username == "ruwan.silva"
    assert await auth.health() == "ok"
