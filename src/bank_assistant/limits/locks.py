"""One turn at a time per conversation.

Two turns running at once on one conversation would interleave their writes to the same
checkpoint and answer out of order. ``hold(key)`` either takes the conversation's lock for the
duration of a turn or raises ``ConflictError`` (409) immediately: we never queue a second turn
behind the first, because the user can't see it waiting.

``RedisTurnLocks`` makes the lock hold across API replicas: ``SET key token NX PX ttl`` takes it
only if free, and it expires on its own if the process holding it dies. Release deletes the key
only if it still holds *our* token (a Lua compare-and-delete), so a turn that overran its TTL
cannot release a lock another turn has since taken.
"""

from __future__ import annotations

import asyncio
import time
import uuid
import weakref
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Protocol

import redis.asyncio as redis
from redis.exceptions import RedisError

from bank_assistant.errors import ConflictError
from bank_assistant.logging_setup import get_logger

log = get_logger(__name__)


class TurnLocks(Protocol):
    def hold(self, key: str) -> AbstractAsyncContextManager[None]: ...

    async def is_held(self, key: str) -> bool: ...


def _busy(key: str) -> ConflictError:
    return ConflictError(
        f"a turn is already running on {key}",
        user_message="I'm still answering your previous message in this conversation.",
    )


class LocalTurnLocks:
    """In-process locks. Weak values: a lock disappears once no turn holds it."""

    def __init__(self) -> None:
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

    @asynccontextmanager
    async def hold(self, key: str) -> AsyncIterator[None]:
        lock = self._locks.setdefault(key, asyncio.Lock())
        if lock.locked():
            raise _busy(key)
        async with lock:
            yield

    async def is_held(self, key: str) -> bool:
        lock = self._locks.get(key)
        return lock is not None and lock.locked()


_RELEASE_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('DEL', KEYS[1])
end
return 0
"""


class RedisTurnLocks:
    """Locks shared by all replicas; per-process locks while Redis is unreachable."""

    def __init__(
        self,
        client: redis.Redis,
        ttl_s: float,
        prefix: str = "helix:turn:",
        retry_after_s: float = 10.0,
    ) -> None:
        self._redis = client
        self._release = client.register_script(_RELEASE_LUA)
        self._ttl_ms = int(ttl_s * 1000)
        self._prefix = prefix
        self._local = LocalTurnLocks()
        self._retry_after_s = retry_after_s
        self._skip_until = 0.0

    @asynccontextmanager
    async def hold(self, key: str) -> AsyncIterator[None]:
        token = uuid.uuid4().hex
        name = self._prefix + key
        if time.monotonic() >= self._skip_until:
            try:
                taken = await self._redis.set(name, token, nx=True, px=self._ttl_ms)
            except (RedisError, OSError, TimeoutError) as exc:
                self._skip_until = time.monotonic() + self._retry_after_s
                log.warning("turn_lock_degraded", error=str(exc))
            else:
                if not taken:
                    raise _busy(key)
                try:
                    async with self._local.hold(key):  # also guards this process cheaply
                        yield
                finally:
                    await self._release_quietly(name, token)
                return
        async with self._local.hold(key):
            yield

    async def is_held(self, key: str) -> bool:
        if await self._local.is_held(key):
            return True
        if time.monotonic() < self._skip_until:
            return False
        try:
            return bool(await self._redis.exists(self._prefix + key))
        except (RedisError, OSError, TimeoutError):
            return False  # the turn itself will find out when it tries to take the lock

    async def _release_quietly(self, name: str, token: str) -> None:
        try:
            await self._release(keys=[name], args=[token])
        except (RedisError, OSError, TimeoutError) as exc:
            # Not fatal: the key expires by itself after the TTL.
            log.warning("turn_lock_release_failed", error=str(exc))
