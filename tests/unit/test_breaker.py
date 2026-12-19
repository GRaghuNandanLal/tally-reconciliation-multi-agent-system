from __future__ import annotations

import pytest

from tally_recon.errors import LLMCircuitOpen
from tally_recon.llm.breaker import BreakerRegistry, BreakerState, CircuitBreaker


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def breaker(clock: Clock, threshold: int = 2) -> CircuitBreaker:
    return CircuitBreaker("m", failure_threshold=threshold, cooldown_s=10, clock=clock)


def test_invalid_configuration_is_refused() -> None:
    with pytest.raises(ValueError, match="threshold"):
        CircuitBreaker("m", failure_threshold=0, cooldown_s=10)
    with pytest.raises(ValueError, match="cooldown"):
        CircuitBreaker("m", failure_threshold=1, cooldown_s=0)


def test_success_resets_the_consecutive_failure_count() -> None:
    clock = Clock()
    b = breaker(clock)
    b.before_call()
    b.record_failure()
    b.record_success()
    b.record_failure()
    assert b.state is BreakerState.CLOSED


def test_half_open_admits_exactly_one_trial() -> None:
    clock = Clock()
    b = breaker(clock, threshold=1)
    b.record_failure()
    assert b.state is BreakerState.OPEN
    with pytest.raises(LLMCircuitOpen):
        b.before_call()
    clock.now = 10.0
    assert b.state is BreakerState.HALF_OPEN
    b.before_call()  # the trial
    with pytest.raises(LLMCircuitOpen):
        b.before_call()  # a second concurrent caller is refused


def test_failed_trial_reopens_for_a_full_cooldown() -> None:
    clock = Clock()
    b = breaker(clock, threshold=1)
    b.record_failure()
    clock.now = 10.0
    b.before_call()
    b.record_failure()
    assert b.state is BreakerState.OPEN
    clock.now = 19.9
    assert b.state is BreakerState.OPEN
    clock.now = 20.0
    assert b.state is BreakerState.HALF_OPEN


def test_released_trial_lets_the_next_caller_try() -> None:
    """A trial that ends without a verdict (a 400, a budget error, a cancel) must not
    leave the breaker stuck half-open with no trial allowed."""
    clock = Clock()
    b = breaker(clock, threshold=1)
    b.record_failure()
    clock.now = 10.0
    b.before_call()
    b.release()
    b.before_call()
    b.record_success()
    assert b.state is BreakerState.CLOSED


def test_registry_keeps_one_breaker_per_model() -> None:
    registry = BreakerRegistry(failure_threshold=1, cooldown_s=5)
    assert registry["a"] is registry["a"]
    registry["b"].record_failure()
    assert registry.states() == {"a": BreakerState.CLOSED, "b": BreakerState.OPEN}
