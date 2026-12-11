"""Per-user token-bucket rate limiting (ADR 010).

A bucket holds up to ``capacity`` tokens and refills continuously at ``refill_per_s``. Each
request takes ``cost`` tokens; if there aren't enough, it is refused and told how long until
there will be (``Retry-After``). Bursts up to the capacity are fine; the long-run rate is the
refill rate. A bucket is stored as just two numbers (tokens, last update) and refilled lazily
when next used, so idle users cost nothing.

``RedisRateLimiter`` keeps buckets in Redis so all API replicas share them. The whole
read-refill-take-write runs as one Lua script: Redis runs scripts atomically, so two replicas
can never both spend the same token. The script reads Redis's own clock (``TIME``) so replicas
with skewed clocks still agree.

``ResilientRateLimiter`` keeps limiting when Redis is down, with per-process buckets: limits
become per-replica (looser) for a while, which beats both failing open (no limit at all) and
failing closed (nobody can use the assistant because a cache is down).
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol

import redis.asyncio as redis
from redis.exceptions import RedisError

from bank_assistant.config import BucketSpec
from bank_assistant.logging_setup import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class Decision:
    allowed: bool
    limit: float  # the bucket's capacity
    remaining: float  # tokens left after this request
    retry_after_s: float = 0.0  # when refused: wait this long for enough tokens


class RateLimiter(Protocol):
    async def acquire(self, key: str, bucket: BucketSpec, cost: float) -> Decision: ...


def take(
    tokens: float, updated: float, now: float, bucket: BucketSpec, cost: float
) -> tuple[float, Decision]:
    """The bucket arithmetic, shared by the in-memory limiter and (in Lua) by Redis."""
    rate = bucket.refill_per_s
    tokens = min(bucket.capacity, tokens + max(0.0, now - updated) * rate)
    if tokens >= cost:
        tokens -= cost
        return tokens, Decision(True, bucket.capacity, tokens)
    return tokens, Decision(False, bucket.capacity, tokens, (cost - tokens) / rate)


class MemoryRateLimiter:
    """Buckets in this process. Bounded: the least recently used buckets are dropped (a
    dropped bucket comes back full, which only ever errs towards allowing)."""

    def __init__(self, max_buckets: int = 10_000) -> None:
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._max = max_buckets

    async def acquire(self, key: str, bucket: BucketSpec, cost: float) -> Decision:
        now = time.monotonic()
        tokens, updated = self._buckets.pop(key, (bucket.capacity, now))
        tokens, decision = take(tokens, updated, now, bucket, cost)
        self._buckets[key] = (tokens, now)
        if len(self._buckets) > self._max:
            self._buckets.popitem(last=False)
        return decision


# KEYS[1] bucket key. ARGV: capacity, refill per second, cost.
# Returns {allowed (0/1), tokens left, retry after (s)}; numbers as strings, because Redis
# truncates Lua numbers to integers on the way out.
_BUCKET_SCRIPT = """
local capacity = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])
local clock = redis.call('TIME')
local now = tonumber(clock[1]) + tonumber(clock[2]) / 1000000
local state = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(state[1]) or capacity
local ts = tonumber(state[2]) or now
tokens = math.min(capacity, tokens + math.max(0, now - ts) * rate)
local allowed = 0
local retry = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  retry = (cost - tokens) / rate
end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now))
-- forget the bucket once it would be full again anyway
redis.call('PEXPIRE', KEYS[1], math.ceil(capacity / rate * 1000) + 1000)
return {allowed, tostring(tokens), tostring(retry)}
"""


class RedisRateLimiter:
    def __init__(self, client: redis.Redis, prefix: str = "helix:ratelimit:") -> None:
        self._script = client.register_script(_BUCKET_SCRIPT)
        self._prefix = prefix

    async def acquire(self, key: str, bucket: BucketSpec, cost: float) -> Decision:
        allowed, tokens, retry = await self._script(
            keys=[self._prefix + key], args=[bucket.capacity, bucket.refill_per_s, cost]
        )
        return Decision(bool(int(allowed)), bucket.capacity, float(tokens), float(retry))


class ResilientRateLimiter:
    """Redis first; per-process buckets while Redis is unreachable."""

    def __init__(
        self,
        primary: RateLimiter,
        fallback: RateLimiter | None = None,
        retry_after_s: float = 10.0,
    ) -> None:
        self.primary = primary
        self.fallback = fallback or MemoryRateLimiter()
        self.retry_after_s = retry_after_s
        self._skip_until = 0.0

    @property
    def degraded(self) -> bool:
        return time.monotonic() < self._skip_until

    async def acquire(self, key: str, bucket: BucketSpec, cost: float) -> Decision:
        if not self.degraded:
            try:
                return await self.primary.acquire(key, bucket, cost)
            except (RedisError, OSError, TimeoutError) as exc:
                # Don't wait on a dead Redis for every request: skip it for a while.
                self._skip_until = time.monotonic() + self.retry_after_s
                log.warning("rate_limit_degraded", error=str(exc), retry_in_s=self.retry_after_s)
        return await self.fallback.acquire(key, bucket, cost)
