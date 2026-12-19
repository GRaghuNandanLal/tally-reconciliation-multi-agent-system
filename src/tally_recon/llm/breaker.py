"""Per-model circuit breaker.

``closed`` → ``open`` after N consecutive *availability* failures (timeout, 429, 5xx,
connection). While ``open`` calls fail fast with ``LLM_CIRCUIT_OPEN`` and the provider is
not contacted. After the cooldown the breaker is ``half_open``: exactly one trial call is
admitted; success closes it, failure re-opens it for another cooldown.

Invalid output, refusals and 4xx do not count: the provider answered, so it is healthy.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from enum import StrEnum

from tally_recon.errors import LLMCircuitOpen


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int,
        cooldown_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1 or cooldown_s <= 0:
            raise ValueError("threshold must be >= 1 and cooldown > 0")
        self.name = name
        self._threshold = failure_threshold
        self._cooldown = cooldown_s
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._trial_in_flight = False

    @property
    def state(self) -> BreakerState:
        if self._opened_at is None:
            return BreakerState.CLOSED
        if self._clock() - self._opened_at >= self._cooldown:
            return BreakerState.HALF_OPEN
        return BreakerState.OPEN

    def before_call(self) -> None:
        """Raise ``LLMCircuitOpen`` unless a call may go to the provider now."""
        state = self.state
        if state is BreakerState.OPEN or (
            state is BreakerState.HALF_OPEN and self._trial_in_flight
        ):
            raise LLMCircuitOpen(f"breaker open for {self.name}")
        if state is BreakerState.HALF_OPEN:
            self._trial_in_flight = True

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None
        self._trial_in_flight = False

    def record_failure(self) -> None:
        """Count one availability failure (call only for those)."""
        if self.state is BreakerState.HALF_OPEN:
            self._open()
            return
        self._failures += 1
        if self._failures >= self._threshold:
            self._open()

    def release(self) -> None:
        """A half-open trial ended without a verdict on availability (e.g. a 400)."""
        self._trial_in_flight = False

    def _open(self) -> None:
        self._opened_at = self._clock()
        self._failures = 0
        self._trial_in_flight = False


class BreakerRegistry:
    """One breaker per model name, shared by every run in the process."""

    def __init__(
        self,
        *,
        failure_threshold: int,
        cooldown_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._threshold, self._cooldown, self._clock = failure_threshold, cooldown_s, clock
        self._breakers: dict[str, CircuitBreaker] = {}

    def __getitem__(self, model: str) -> CircuitBreaker:
        if model not in self._breakers:
            self._breakers[model] = CircuitBreaker(
                model,
                failure_threshold=self._threshold,
                cooldown_s=self._cooldown,
                clock=self._clock,
            )
        return self._breakers[model]

    def states(self) -> dict[str, BreakerState]:
        return {name: b.state for name, b in self._breakers.items()}
