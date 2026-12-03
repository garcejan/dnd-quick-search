"""Per-client request limits (sliding windows, in memory).

Each API process keeps its own counters, which is fine for one replica. With several replicas, move
the counters to Redis (PLAN.md §7.2).
"""

import threading
import time
from collections import deque

from fastapi import HTTPException, Request

MAX_KEYS = 50_000


class RateLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str, limits: list[tuple[int, int]]) -> int | None:
        """Record a request if every (max_requests, window_seconds) limit allows it.

        Returns None when allowed, or the number of seconds to wait."""
        now = time.monotonic()
        longest = max(window for _, window in limits)
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= longest:
                hits.popleft()
            for max_requests, window in limits:
                recent = [t for t in hits if now - t < window]
                if len(recent) >= max_requests:
                    return max(1, int(window - (now - recent[0])) + 1)
            hits.append(now)
            if len(self._hits) > MAX_KEYS:
                self._prune(now, longest)
        return None

    def _prune(self, now: float, longest: int) -> None:
        for key in [k for k, v in self._hits.items() if not v or now - v[-1] >= longest]:
            del self._hits[key]

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def client_ip(request: Request) -> str:
    # Behind the ingress, uvicorn's --proxy-headers sets request.client from X-Forwarded-For.
    return request.client.host if request.client else "unknown"


def enforce(limiter: RateLimiter, key: str, limits: list[tuple[int, int]]) -> None:
    retry_after = limiter.hit(key, limits)
    if retry_after is not None:
        raise HTTPException(
            429, f"too many requests; try again in {retry_after} s", headers={"Retry-After": str(retry_after)}
        )
