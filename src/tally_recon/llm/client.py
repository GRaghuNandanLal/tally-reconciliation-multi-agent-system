"""The one resilient entry point for every model call (``StructuredLLM`` implementation).

For each request (docs/error-handling.md §3):

1. **Budgets** (before spending): run deadline, run token reservation, daily spend cap.
2. **Models**: the primary, then the fallback if the primary failed for *availability*
   reasons (timeout, 429, 5xx, connection, open circuit).
3. **Per model**: circuit breaker check, then up to ``1 + LLM_MAX_RETRIES`` attempts;
   only retryable errors are retried, with full-jitter exponential backoff that honours
   ``Retry-After`` and never sleeps past the run deadline.
4. **Validation**: refusal → ``LLM_REFUSAL``; truncated output → ``LLM_INVALID_OUTPUT``;
   schema-invalid output → ONE repair call that lists the validation errors (field paths
   and messages only, never document text or the bad output); still invalid →
   ``LLM_INVALID_OUTPUT``.
5. **Accounting**: every provider call (successful or not) is recorded with tokens, cost,
   latency and outcome code. Prompts and responses are never logged.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import structlog
from pydantic import BaseModel, ValidationError

from tally_recon.config import Settings
from tally_recon.errors import (
    LLMError,
    LLMInvalidOutput,
    LLMRateLimited,
    LLMRefusal,
    LLMTimeout,
    LLMUnavailable,
)
from tally_recon.llm.base import LLMRequest, LLMResponse
from tally_recon.llm.breaker import BreakerRegistry
from tally_recon.llm.budget import (
    LLMCallRecord,
    Prices,
    RunBudget,
    SpendLedger,
    check_daily_cap,
    current_budget,
    estimate_input_tokens,
)
from tally_recon.llm.provider import (
    ChatProvider,
    OpenAIProvider,
    RawCompletion,
    strict_json_schema,
)
from tally_recon.schemas.common import LLMUsage

log = structlog.get_logger(__name__)

AVAILABILITY_ERRORS = (LLMTimeout, LLMRateLimited, LLMUnavailable)
"""Failures that make the fallback model worth trying (``LLMCircuitOpen`` is a subclass)."""

MAX_RETRY_AFTER_S = 60.0
"""A provider asking us to wait longer than this fails the call instead."""

BACKSTOP_GRACE_S = 5.0
"""``asyncio.timeout`` margin over the SDK's own timeout, in case the SDK hangs."""

MAX_REPAIR_ERRORS = 10

REPAIR_SUFFIX = (
    "\n\nYour previous answer did not match the required JSON schema. Problems "
    "(field path: message):\n{errors}\nAnswer again with valid JSON only."
)

CallObserver = Callable[[LLMCallRecord], Awaitable[None]]


@dataclass(frozen=True)
class LLMPolicy:
    primary_model: str
    fallback_model: str | None
    call_timeout_s: float
    max_retries: int
    backoff_base_s: float
    backoff_max_s: float
    prices: Prices
    daily_cap_usd: Decimal

    @classmethod
    def from_settings(cls, settings: Settings, *, model: str | None = None) -> LLMPolicy:
        primary = model or settings.openai_model
        if not primary:
            raise ValueError("no model configured")  # settings validation prevents this
        fallback = settings.openai_fallback_model
        return cls(
            primary_model=primary,
            fallback_model=fallback if fallback and fallback != primary else None,
            call_timeout_s=settings.llm_call_timeout_s,
            max_retries=settings.llm_max_retries,
            backoff_base_s=settings.llm_backoff_base_s,
            backoff_max_s=settings.llm_backoff_max_s,
            prices=Prices(
                settings.llm_input_price_per_mtok_usd or Decimal(0),
                settings.llm_output_price_per_mtok_usd or Decimal(0),
            ),
            daily_cap_usd=settings.daily_spend_cap_usd,
        )

    @property
    def models(self) -> tuple[str, ...]:
        return (
            (self.primary_model,)
            if self.fallback_model is None
            else (
                self.primary_model,
                self.fallback_model,
            )
        )


_SCHEMAS: dict[type[BaseModel], dict[str, Any]] = {}


def _schema_for(schema: type[BaseModel]) -> dict[str, Any]:
    if schema not in _SCHEMAS:
        _SCHEMAS[schema] = strict_json_schema(schema)
    return _SCHEMAS[schema]


class _InvalidOutput(Exception):
    """Internal control flow for the repair path; never escapes this module."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class _Call:
    raw: RawCompletion
    model: str
    usage: LLMUsage


class ResilientLLM:
    def __init__(
        self,
        provider: ChatProvider,
        policy: LLMPolicy,
        *,
        ledger: SpendLedger,
        breakers: BreakerRegistry,
        observers: Sequence[CallObserver] = (),
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._provider = provider
        self._policy = policy
        self._ledger = ledger
        self._breakers = breakers
        self._observers = tuple(observers)
        self._sleep = sleep
        self._rng = rng or random.Random()  # noqa: S311 - jitter, not cryptography
        self._now = now
        self._clock = clock

    @property
    def model_name(self) -> str:
        return self._policy.primary_model

    async def complete[T: BaseModel](self, request: LLMRequest[T]) -> LLMResponse[T]:
        first = await self._call_models(request, request.user, self._policy.models)
        try:
            parsed = self._parse(request.schema, first.raw)
            return LLMResponse(parsed=parsed, model=first.model, usage=first.usage)
        except _InvalidOutput as bad:
            log.warning(
                "llm.repair", node=request.node, model=first.model, problems=len(bad.problems)
            )
            repair_user = request.user + REPAIR_SUFFIX.format(errors="\n".join(bad.problems))
            second = await self._call_models(request, repair_user, (first.model,))
            usage = first.usage + second.usage
            try:
                parsed = self._parse(request.schema, second.raw)
            except _InvalidOutput as still_bad:
                raise LLMInvalidOutput(f"after repair: {still_bad.problems[:3]}") from None
            return LLMResponse(parsed=parsed, model=second.model, usage=usage)

    # -- validation -----------------------------------------------------------------------
    @staticmethod
    def _parse[T: BaseModel](schema: type[T], raw: RawCompletion) -> T:
        if raw.refusal or raw.finish_reason == "content_filter":
            raise LLMRefusal(f"finish_reason={raw.finish_reason}")
        if raw.finish_reason == "length":
            # Repairing a truncated answer with the same output limit would truncate again.
            raise LLMInvalidOutput("output truncated at max_output_tokens")
        if not raw.content or not raw.content.strip():
            raise _InvalidOutput(["(root): empty output"])
        try:
            return schema.model_validate_json(raw.content)
        except ValidationError as exc:
            problems = [
                f"{'.'.join(str(p) for p in err['loc']) or '(root)'}: {err['msg']}"
                for err in exc.errors(include_input=False, include_url=False)[:MAX_REPAIR_ERRORS]
            ]
            raise _InvalidOutput(problems) from None

    # -- models and retries ----------------------------------------------------------------
    async def _call_models(
        self, request: LLMRequest[Any], user: str, models: Sequence[str]
    ) -> _Call:
        last: LLMError | None = None
        for model in models:
            try:
                return await self._call_with_retries(request, user, model)
            except AVAILABILITY_ERRORS as exc:
                last = exc
                if model != models[-1]:
                    log.warning(
                        "llm.fallback", node=request.node, failed_model=model, code=exc.code
                    )
        if last is None:  # pragma: no cover - models is never empty
            raise LLMUnavailable("no model configured")
        raise last

    async def _call_with_retries(self, request: LLMRequest[Any], user: str, model: str) -> _Call:
        breaker = self._breakers[model]
        attempts = 1 + self._policy.max_retries
        for attempt in range(1, attempts + 1):
            breaker.before_call()
            try:
                call = await self._call_once(request, user, model, attempt)
            except LLMError as error:
                if not error.retryable:
                    breaker.release()
                    raise
                breaker.record_failure()
                if attempt == attempts:
                    raise
                delay = self._retry_delay(attempt, error)
                budget = current_budget()
                if delay > MAX_RETRY_AFTER_S or (
                    budget is not None and delay >= budget.remaining_s()
                ):
                    raise
                await self._sleep(delay)
            except BaseException:  # budget errors, cancellation: no verdict on availability
                breaker.release()
                raise
            else:
                breaker.record_success()
                return call
        raise AssertionError("unreachable")  # pragma: no cover

    def _retry_delay(self, attempt: int, error: LLMError) -> float:
        """Full jitter: uniform(0, min(max, base * 2^(attempt-1))), at least Retry-After."""
        ceiling = min(self._policy.backoff_max_s, self._policy.backoff_base_s * 2 ** (attempt - 1))
        delay = self._rng.uniform(0, ceiling)
        if isinstance(error, LLMRateLimited) and error.retry_after_s is not None:
            delay = max(delay, error.retry_after_s)
        return delay

    async def _call_once(
        self, request: LLMRequest[Any], user: str, model: str, attempt: int
    ) -> _Call:
        budget = current_budget()
        timeout = self._policy.call_timeout_s
        estimate_in = estimate_input_tokens(request.system, user)
        reservation = 0
        if budget is not None:
            timeout = min(timeout, budget.check_time())
            reservation = budget.reserve(estimate_in + request.max_output_tokens)
        try:
            await check_daily_cap(
                self._ledger,
                cap_usd=self._policy.daily_cap_usd,
                worst_case_usd=self._policy.prices.cost(estimate_in, request.max_output_tokens),
                now=self._now(),
            )
        except BaseException:
            if budget is not None:
                budget.settle(reservation, 0)
            raise
        return await self._provider_call(
            request, user, model, attempt, timeout, budget, reservation
        )

    async def _provider_call(
        self,
        request: LLMRequest[Any],
        user: str,
        model: str,
        attempt: int,
        timeout: float,
        budget: RunBudget | None,
        reservation: int,
    ) -> _Call:
        started = self._clock()
        raw: RawCompletion | None = None
        error: LLMError | None = None
        try:
            async with asyncio.timeout(timeout + BACKSTOP_GRACE_S):
                raw = await self._provider.complete(
                    model=model,
                    system=request.system,
                    user=user,
                    schema_name=request.schema.__name__,
                    json_schema=_schema_for(request.schema),
                    max_output_tokens=request.max_output_tokens,
                    timeout_s=timeout,
                )
        except TimeoutError:
            error = LLMTimeout("backstop timeout")
        except LLMError as exc:
            error = exc
        finally:
            tokens_in = raw.input_tokens if raw else 0
            tokens_out = raw.output_tokens if raw else 0
            if budget is not None:
                budget.settle(reservation, tokens_in + tokens_out)
        cost = self._policy.prices.cost(tokens_in, tokens_out)
        record = LLMCallRecord(
            run_id=budget.run_id if budget else None,
            node=request.node,
            model=model,
            outcome="ok" if error is None else error.code.value,
            attempt=attempt,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost_usd=cost,
            latency_ms=round((self._clock() - started) * 1000),
            at=self._now(),
        )
        await self._record(record)
        if error is not None or raw is None:
            raise error or LLMUnavailable("no completion")
        usage = LLMUsage(calls=1, input_tokens=tokens_in, output_tokens=tokens_out, cost_usd=cost)
        return _Call(raw=raw, model=model, usage=usage)

    async def _record(self, record: LLMCallRecord) -> None:
        log.info(
            "llm.call",
            node=record.node,
            model=record.model,
            attempt=record.attempt,
            outcome=record.outcome,
            latency_ms=record.latency_ms,
            input_tokens=record.input_tokens,
            output_tokens=record.output_tokens,
            cost_usd=str(record.cost_usd),
        )
        await self._ledger.record_llm_call(record)
        for observer in self._observers:
            await observer(record)


def create_llm(
    settings: Settings,
    *,
    ledger: SpendLedger,
    observers: Sequence[CallObserver] = (),
    provider: ChatProvider | None = None,
) -> ResilientLLM:
    """The production LLM: OpenAI (or ``OPENAI_BASE_URL``) behind the resilience policy.

    ``provider`` lets tests and the offline evaluation inject a fake provider while
    keeping every other part of the policy real.
    """
    if provider is None:
        if settings.openai_api_key is None:
            raise ValueError("OPENAI_API_KEY missing")  # settings validation prevents this
        provider = OpenAIProvider(
            api_key=settings.openai_api_key.get_secret_value(),
            base_url=settings.openai_base_url,
        )
    return ResilientLLM(
        provider,
        LLMPolicy.from_settings(settings),
        ledger=ledger,
        breakers=BreakerRegistry(
            failure_threshold=settings.circuit_breaker_failure_threshold,
            cooldown_s=settings.circuit_breaker_cooldown_s,
        ),
        observers=observers,
    )
