"""Per-client sliding-window limit on run creation (in memory, single process: D8)."""

from __future__ import annotations

import time
from collections import OrderedDict, deque
from collections.abc import Callable

from tally_recon.errors import RateLimitExceededError


class RateLimiter:
    def __init__(
        self,
        limit: int,
        *,
        window_s: float = 60.0,
        max_clients: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._limit = limit
        self._window = window_s
        self._max_clients = max_clients
        self._clock = clock
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()

    def hit(self, client: str) -> None:
        """Count one request, or raise ``RATE_LIMITED`` with the seconds until a slot frees."""
        now = self._clock()
        hits = self._hits.pop(client, None) or deque()
        while hits and now - hits[0] >= self._window:
            hits.popleft()
        if len(hits) >= self._limit:
            self._hits[client] = hits
            raise RateLimitExceededError(
                f"{len(hits)} runs in {self._window:.0f}s",
                retry_after_s=self._window - (now - hits[0]),
            )
        hits.append(now)
        self._hits[client] = hits  # most recently used last
        while len(self._hits) > self._max_clients:
            self._hits.popitem(last=False)  # bounded memory under many clients
