"""Token buckets and turn locks: in memory, and in Redis (fakeredis runs the real Lua scripts)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest
from fakeredis import FakeAsyncRedis
from redis.exceptions import ConnectionError as RedisConnectionError

from bank_assistant.config import BucketSpec
from bank_assistant.errors import ConflictError
from bank_assistant.limits import ratelimit
from bank_assistant.limits.locks import LocalTurnLocks, RedisTurnLocks
from bank_assistant.limits.ratelimit import (
    Decision,
    MemoryRateLimiter,
    RedisRateLimiter,
    ResilientRateLimiter,
    take,
)

BUCKET = BucketSpec(capacity=3, per_minute=60)  # 3 at once, then 1 per second


@pytest.fixture
async def fake_redis() -> AsyncIterator[FakeAsyncRedis]:
    client = FakeAsyncRedis()
    yield client
    await client.aclose()


def test_bucket_arithmetic() -> None:
    tokens, decision = take(3.0, 0.0, 0.0, BUCKET, 1.0)
    assert (tokens, decision.allowed, decision.remaining) == (2.0, True, 2.0)
    tokens, decision = take(0.5, 0.0, 0.0, BUCKET, 1.0)
    assert not decision.allowed
    assert decision.retry_after_s == pytest.approx(0.5)
    tokens, decision = take(0.0, 0.0, 100.0, BUCKET, 1.0)  # long idle: refills to capacity only
    assert decision.remaining == 2.0


async def test_memory_limiter_allows_a_burst_then_refills(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(ratelimit.time, "monotonic", lambda: now[0])
    limiter = MemoryRateLimiter()
    results = [(await limiter.acquire("u", BUCKET, 1)).allowed for _ in range(4)]
    assert results == [True, True, True, False]
    refused = await limiter.acquire("u", BUCKET, 1)
    assert refused.retry_after_s == pytest.approx(1.0)
    assert (await limiter.acquire("other-user", BUCKET, 1)).allowed  # buckets are per key
    now[0] += 1.0
    assert (await limiter.acquire("u", BUCKET, 1)).allowed


async def test_memory_limiter_is_bounded() -> None:
    limiter = MemoryRateLimiter(max_buckets=2)
    for key in "abc":
        await limiter.acquire(key, BUCKET, 1)
    assert list(limiter._buckets) == ["b", "c"]


async def test_redis_limiter_shares_one_bucket_across_replicas(fake_redis: FakeAsyncRedis) -> None:
    # The script uses the real clock, so refill slowly: a busy machine must not change the result.
    slow = BucketSpec(capacity=3, per_minute=0.6)
    replica_a, replica_b = RedisRateLimiter(fake_redis), RedisRateLimiter(fake_redis)
    decisions = [await r.acquire("user:u", slow, 1) for r in (replica_a, replica_b, replica_a)]
    assert [d.remaining for d in decisions] == pytest.approx([2, 1, 0], abs=0.01)
    refused = await replica_b.acquire("user:u", slow, 1)
    assert not refused.allowed
    assert 90 < refused.retry_after_s <= 100  # one token at 0.01 per second
    assert 0 < await fake_redis.pttl("helix:ratelimit:user:u") <= 301_000  # forgotten when full


async def test_redis_limiter_never_overspends_under_concurrency(fake_redis: FakeAsyncRedis) -> None:
    limiter = RedisRateLimiter(fake_redis)
    bucket = BucketSpec(capacity=10, per_minute=0.001)  # effectively no refill during the test
    decisions = await asyncio.gather(*(limiter.acquire("k", bucket, 1) for _ in range(50)))
    assert sum(d.allowed for d in decisions) == 10


class BrokenLimiter:
    calls = 0

    async def acquire(self, key: str, bucket: BucketSpec, cost: float) -> Decision:
        self.calls += 1
        raise RedisConnectionError("redis is down")


async def test_resilient_limiter_falls_back_and_stops_hammering_redis() -> None:
    broken = BrokenLimiter()
    limiter = ResilientRateLimiter(broken, retry_after_s=60)
    results = [(await limiter.acquire("u", BUCKET, 1)).allowed for _ in range(4)]
    assert results == [True, True, True, False]  # still limited, by the local bucket
    assert broken.calls == 1  # Redis is skipped while it is known to be down
    assert limiter.degraded


# --- turn locks ---------------------------------------------------------------------------------


async def test_local_lock_refuses_a_second_turn() -> None:
    locks = LocalTurnLocks()
    async with locks.hold("t"):
        assert await locks.is_held("t")
        with pytest.raises(ConflictError):
            async with locks.hold("t"):
                pass
    assert not await locks.is_held("t")
    async with locks.hold("t"):  # free again
        pass


async def test_redis_lock_is_shared_and_expires(fake_redis: FakeAsyncRedis) -> None:
    replica_a = RedisTurnLocks(fake_redis, ttl_s=60)
    replica_b = RedisTurnLocks(fake_redis, ttl_s=60)
    async with replica_a.hold("u::t"):
        assert await replica_b.is_held("u::t")
        with pytest.raises(ConflictError):
            async with replica_b.hold("u::t"):
                pass
        assert 0 < await fake_redis.pttl("helix:turn:u::t") <= 60_000
    assert not await replica_b.is_held("u::t")


async def test_redis_lock_release_only_deletes_its_own_token(fake_redis: FakeAsyncRedis) -> None:
    locks = RedisTurnLocks(fake_redis, ttl_s=60)
    async with locks.hold("t"):
        # Our lock expired mid-turn and another turn took it: we must not release theirs.
        await fake_redis.set("helix:turn:t", "someone-else")
    assert await fake_redis.get("helix:turn:t") == b"someone-else"


async def test_redis_lock_degrades_to_local_locks(fake_redis: FakeAsyncRedis) -> None:
    locks = RedisTurnLocks(fake_redis, ttl_s=60)
    await fake_redis.aclose()

    async def broken(*args: object, **kwargs: object) -> None:
        raise RedisConnectionError("down")

    locks._redis.set = broken  # type: ignore[method-assign]
    async with locks.hold("t"):
        assert await locks.is_held("t")
        with pytest.raises(ConflictError):
            async with locks.hold("t"):
                pass
