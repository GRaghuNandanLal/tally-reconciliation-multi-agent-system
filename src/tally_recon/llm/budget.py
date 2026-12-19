"""Budgets, enforced *before* a call so an exceeded budget never costs anything.

* **Run token budget**: each call reserves a conservative estimate (``ceil(chars / 3)`` +
  ``max_output_tokens``) and settles to the actual tokens afterwards, so concurrent calls
  in one run cannot jointly overshoot the budget.
* **Run time budget**: a deadline (monotonic clock) checked before each call; per-call
  timeouts shrink to fit it.
* **Daily spend cap**: today's (UTC) recorded spend plus this call's worst-case cost must
  stay under the cap. Concurrent runs can overshoot by at most one worst-case call each
  (accepted, documented).

The current run's budget travels in a ``ContextVar`` that the service sets around each
graph invocation; LangGraph copies the context into node tasks.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Protocol
from uuid import UUID

from tally_recon.errors import DailySpendCapExceeded, RunTimeBudgetExceeded, RunTokenBudgetExceeded

MTOK = Decimal(1_000_000)


@dataclass(frozen=True)
class Prices:
    input_per_mtok_usd: Decimal
    output_per_mtok_usd: Decimal

    def cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        return (
            Decimal(input_tokens) * self.input_per_mtok_usd / MTOK
            + Decimal(output_tokens) * self.output_per_mtok_usd / MTOK
        )


def estimate_input_tokens(*texts: str) -> int:
    """Deliberately conservative: ~3 characters per token (real English is ~4)."""
    return math.ceil(sum(len(t) for t in texts) / 3)


@dataclass
class RunBudget:
    run_id: UUID | None
    token_limit: int
    deadline: float
    """``clock()`` value after which no new call may start."""
    tokens_used: int = 0
    clock: Callable[[], float] = time.monotonic
    _reserved: int = field(default=0, repr=False)

    @classmethod
    def start(
        cls,
        run_id: UUID | None,
        *,
        token_limit: int,
        timeout_s: float,
        tokens_used: int = 0,
        clock: Callable[[], float] = time.monotonic,
    ) -> RunBudget:
        return cls(run_id, token_limit, clock() + timeout_s, tokens_used, clock)

    def remaining_s(self) -> float:
        return self.deadline - self.clock()

    def check_time(self) -> float:
        remaining = self.remaining_s()
        if remaining <= 0:
            raise RunTimeBudgetExceeded(f"deadline passed by {-remaining:.1f}s")
        return remaining

    def reserve(self, estimate: int) -> int:
        """Reserve ``estimate`` tokens or raise. Returns the reservation to settle."""
        if self.tokens_used + self._reserved + estimate > self.token_limit:
            raise RunTokenBudgetExceeded(
                f"used {self.tokens_used} + reserved {self._reserved} + estimate {estimate} "
                f"> {self.token_limit}"
            )
        self._reserved += estimate
        return estimate

    def settle(self, reservation: int, actual_tokens: int) -> None:
        self._reserved -= reservation
        self.tokens_used += actual_tokens


_current: ContextVar[RunBudget | None] = ContextVar("run_budget", default=None)


def current_budget() -> RunBudget | None:
    return _current.get()


@contextmanager
def budget_scope(budget: RunBudget) -> Iterator[RunBudget]:
    token = _current.set(budget)
    try:
        yield budget
    finally:
        _current.reset(token)


# --------------------------------------------------------------------------------------- #
# Spend ledger
# --------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LLMCallRecord:
    """One provider call (successful or not): the source of truth for spend and latency."""

    run_id: UUID | None
    node: str
    model: str
    outcome: str
    """``ok`` or an ``ErrorCode`` value."""
    attempt: int
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal
    latency_ms: int
    at: datetime


class SpendLedger(Protocol):
    async def record_llm_call(self, call: LLMCallRecord) -> None: ...

    async def spend_since(self, since: datetime) -> Decimal: ...


class MemorySpendLedger:
    """In-process ledger for tests and the offline evaluation."""

    def __init__(self) -> None:
        self.calls: list[LLMCallRecord] = []

    async def record_llm_call(self, call: LLMCallRecord) -> None:
        self.calls.append(call)

    async def spend_since(self, since: datetime) -> Decimal:
        return sum((c.cost_usd for c in self.calls if c.at >= since), Decimal(0))


def utc_midnight(now: datetime) -> datetime:
    return now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


async def check_daily_cap(
    ledger: SpendLedger, *, cap_usd: Decimal, worst_case_usd: Decimal, now: datetime
) -> None:
    spent = await ledger.spend_since(utc_midnight(now))
    if spent + worst_case_usd > cap_usd:
        raise DailySpendCapExceeded(
            f"spent {spent:.4f} + worst case {worst_case_usd:.4f} > {cap_usd}"
        )
