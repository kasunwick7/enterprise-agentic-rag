"""Live checks against the Docker services (Keycloak, Redis, Postgres).

Start them first: ``uv run bank-dev-setup`` then ``docker compose -f infra/compose.yaml up -d``.
Run with ``pytest -m integration tests/integration/test_live_infra.py``. No LLM calls.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator

import httpx
import pytest

from bank_assistant.auth.keycloak import KeycloakJWTAuth
from bank_assistant.auth.principal import Principal, Role
from bank_assistant.config import BucketSpec, Settings
from bank_assistant.devtools.setup import INFRA_ENV, _read_env
from bank_assistant.errors import AuthorizationError, ConflictError
from bank_assistant.graph.memory import open_checkpointer
from bank_assistant.limits.locks import RedisTurnLocks
from bank_assistant.limits.ratelimit import RedisRateLimiter
from bank_assistant.limits.redis_client import open_redis
from tests.unit.api.test_api import answering_harness, api_client

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def live() -> Settings:
    if not INFRA_ENV.exists():
        pytest.skip("run `uv run bank-dev-setup` and start infra/compose.yaml")
    settings = Settings()
    try:
        httpx.get(f"{settings.auth.keycloak.issuer}/.well-known/openid-configuration", timeout=3)
    except httpx.HTTPError:
        pytest.skip("Keycloak is not running (docker compose -f infra/compose.yaml up -d)")
    return settings


def password_token(username: str) -> str:
    """Dev-only password grant (the helix-dev-cli client)."""
    password = _read_env(INFRA_ENV)["HELIX_DEMO_PASSWORD"]
    response = httpx.post(
        "http://localhost:8080/realms/helix/protocol/openid-connect/token",
        data={
            "grant_type": "password",
            "client_id": "helix-dev-cli",
            "username": username,
            "password": password,
        },
        timeout=10,
    )
    response.raise_for_status()
    return str(response.json()["access_token"])


@pytest.fixture
async def redis_client(live: Settings) -> AsyncIterator[object]:
    async with open_redis(live.redis) as client:
        yield client


async def test_keycloak_tokens_become_principals(live: Settings) -> None:
    auth = KeycloakJWTAuth(live.auth.keycloak)
    try:
        aisha = await auth.authenticate(password_token("aisha.khan"))
        assert (aisha.username, aisha.role, aisha.department) == (
            "aisha.khan",
            Role.ADMIN,
            "security",
        )
        with pytest.raises(AuthorizationError):  # signs in, but has no assistant role
            await auth.authenticate(password_token("noah.perera"))
    finally:
        await auth.aclose()


async def test_api_accepts_keycloak_tokens(live: Settings, settings: Settings) -> None:
    settings = settings.model_copy(update={"auth": live.auth})
    async with api_client(settings, answering_harness(settings)) as client:
        me = await client.get(
            "/v1/me", headers={"Authorization": f"Bearer {password_token('ruwan.silva')}"}
        )
        assert me.status_code == 200
        assert (me.json()["role"], me.json()["clearance"]) == ("analyst", "confidential")
        forbidden = await client.get(
            "/v1/me", headers={"Authorization": f"Bearer {password_token('noah.perera')}"}
        )
        assert forbidden.status_code == 403
        assert (
            await client.get("/v1/me", headers={"Authorization": "Bearer dev-token-mei"})
        ).status_code == 401


async def test_redis_rate_limit_is_atomic(redis_client: object) -> None:
    limiter = RedisRateLimiter(redis_client)  # type: ignore[arg-type]
    key = f"it:{uuid.uuid4().hex}"
    bucket = BucketSpec(capacity=5, per_minute=0.01)
    decisions = await asyncio.gather(*(limiter.acquire(key, bucket, 1) for _ in range(25)))
    assert sum(d.allowed for d in decisions) == 5


async def test_redis_turn_lock_spans_replicas(redis_client: object) -> None:
    replica_a = RedisTurnLocks(redis_client, ttl_s=30)  # type: ignore[arg-type]
    replica_b = RedisTurnLocks(redis_client, ttl_s=30)  # type: ignore[arg-type]
    key = f"it::{uuid.uuid4().hex}"
    async with replica_a.hold(key):
        with pytest.raises(ConflictError):
            async with replica_b.hold(key):
                pass
    async with replica_b.hold(key):  # released
        pass


async def test_postgres_checkpoints_survive_a_restart(live: Settings, settings: Settings) -> None:
    settings = settings.model_copy(update={"memory": live.memory})
    thread = f"it-{uuid.uuid4().hex[:8]}"
    async with open_checkpointer(live.memory) as saver:
        harness = answering_harness(settings)
        harness.service.graph.checkpointer = saver
        principal = Principal(user_id="it-pg", username="it-pg", role=Role.VIEWER)
        _ = [e async for e in harness.service.stream_turn(principal, thread, "Why?")]
    async with open_checkpointer(live.memory) as saver:  # a new connection pool: a "restart"
        harness = answering_harness(settings)
        harness.service.graph.checkpointer = saver
        history = await harness.service.history(principal, thread)
        assert [m["role"] for m in history] == ["user", "assistant"]
        await harness.service.delete_thread(principal, thread)
        assert await harness.service.history(principal, thread) == []
