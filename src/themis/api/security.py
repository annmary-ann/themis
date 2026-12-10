"""API keys and per-caller rate limits (#21).

Keys come from ``THEMIS_API_KEYS`` (comma-separated). A request presents one as
``Authorization: Bearer <key>`` or ``X-API-Key: <key>``. With no keys configured the API
is open, which is for local development only: ``build_services`` refuses to start
without keys when ``THEMIS_ENV=prod``. Keys are never logged; a caller is identified by
a short hash of its key (or by its IP address when the API is open).

Rate limits are token buckets per caller, one for ``/ask`` (each answer costs several
model calls) and a looser one for everything else. They live in this process's memory,
which is right for the single-process v1 deployment; several processes would need a
shared store such as Redis.
"""

from __future__ import annotations

import hashlib
import hmac
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Policy:
    keys: frozenset[str] = frozenset()  # empty: the API is open (development only)
    ask_per_minute: int = 6
    reads_per_minute: int = 120
    max_body_bytes: int = 16_384
    ask_timeout_s: float = 300.0
    heartbeat_s: float = 15.0  # /ask keep-alive comment while a step runs; 0 = none

    @property
    def open(self) -> bool:
        return not self.keys

    def caller(self, presented: str | None, client: str) -> str | None:
        """Who is calling: a key's id, the client's address if the API is open, or None
        for a missing or unknown key."""
        if self.open:
            return f"ip:{client}"
        if presented is None:
            return None
        for key in self.keys:  # compare every key in constant time
            if hmac.compare_digest(presented.encode(), key.encode()):
                return key_id(key)
        return None


def key_id(key: str) -> str:
    return "key:" + hashlib.sha256(key.encode()).hexdigest()[:8]


@dataclass
class RateLimiter:
    """Token bucket per caller: up to ``per_minute`` at once, refilled evenly."""

    per_minute: int
    clock: Callable[[], float] = time.monotonic
    _buckets: dict[str, tuple[float, float]] = field(default_factory=dict)  # tokens, at
    _lock: threading.Lock = field(default_factory=threading.Lock)

    MAX_CALLERS = 10_000  # forget idle callers beyond this, so memory stays bounded

    def take(self, caller: str) -> float:
        """Spend one token. Returns 0 if allowed, else seconds until a token is free."""
        rate = self.per_minute / 60.0
        with self._lock:
            now = self.clock()
            tokens, at = self._buckets.get(caller, (float(self.per_minute), now))
            tokens = min(float(self.per_minute), tokens + (now - at) * rate)
            if tokens >= 1:
                self._buckets[caller] = (tokens - 1, now)
                if len(self._buckets) > self.MAX_CALLERS:
                    self._forget_idle(now)
                return 0.0
            self._buckets[caller] = (tokens, now)
            return (1 - tokens) / rate

    def _forget_idle(self, now: float) -> None:
        full_after = 60.0  # an idle minute refills any bucket: nothing to remember
        for caller, (_, at) in list(self._buckets.items()):
            if now - at > full_after:
                del self._buckets[caller]
