"""LLM provider faults, injected at the HTTP layer under the real OpenAI SDK.

Part 1 drives the resilient client directly; part 2 runs a whole reconciliation with the
analyst's HTTP calls failing and checks the run degrades to human review, not a crash.
"""

from __future__ import annotations

import httpx2
import pytest
from structlog.testing import capture_logs

from tally_recon.errors import (
    ErrorCode,
    LLMAuthFailed,
    LLMCircuitOpen,
    LLMInvalidOutput,
    LLMRateLimited,
    LLMRefusal,
    LLMRequestRejected,
    LLMTimeout,
    LLMUnavailable,
)
from tally_recon.llm.base import LLMRequest
from tally_recon.llm.breaker import BreakerRegistry, BreakerState
from tally_recon.llm.budget import MemorySpendLedger
from tally_recon.schemas.common import RecommendedAction, Severity
from tally_recon.schemas.llm import LLMCitedFact, LLMExceptionAnalysis
from tally_recon.schemas.review import ReviewItemStatus
from tally_recon.schemas.run import ErrorScope, RunStatus
from tests.failure_modes.fake_openai import (
    FakeOpenAI,
    Sleeps,
    completion,
    error,
    json_reply,
    resilient,
    times,
)
from tests.fakes import FactfulLLM, RoutingLLM
from tests.support import MULTI, PRICE, demo, open_service, run_to_pause

ANSWER = LLMExceptionAnalysis(
    explanation="Unit price is above the purchase order.",
    severity=Severity.MEDIUM,
    recommended_action=RecommendedAction.HOLD,
    cited_facts=[LLMCitedFact(key="k", value="v")],
)
DOCUMENT_TEXT = "CONFIDENTIAL-DOCUMENT-TEXT-7731"


def request() -> LLMRequest[LLMExceptionAnalysis]:
    return LLMRequest(
        schema=LLMExceptionAnalysis, system="system", user=DOCUMENT_TEXT, node="analyst"
    )


# --------------------------------------------------------------------------------------- #
# Part 1: the resilient client against a faulty endpoint
# --------------------------------------------------------------------------------------- #
@pytest.mark.covers(ErrorCode.LLM_RATE_LIMITED)
async def test_429_is_retried_after_the_retry_after_delay() -> None:
    sleeps = Sleeps()
    fake = FakeOpenAI().script(error(429, {"retry-after": "3"}), json_reply(ANSWER))
    response = await resilient(fake, sleeps=sleeps).complete(request())
    assert response.parsed == ANSWER
    assert sleeps.calls == [3.0]  # honoured exactly (jitter ceiling is 0.5 s)
    assert len(fake.requests) == 2


@pytest.mark.covers(ErrorCode.LLM_RATE_LIMITED)
async def test_429_asking_for_an_unreasonable_wait_fails_fast() -> None:
    sleeps = Sleeps()
    fake = FakeOpenAI().script(error(429, {"retry-after": "3600"}))
    with pytest.raises(LLMRateLimited) as exc:
        await resilient(fake, sleeps=sleeps).complete(request())
    assert exc.value.retry_after_s == 3600
    assert sleeps.calls == [] and len(fake.requests) == 1


@pytest.mark.covers(ErrorCode.LLM_TIMEOUT)
async def test_timeouts_are_retried_with_jittered_backoff_then_raised() -> None:
    sleeps = Sleeps()
    fake = FakeOpenAI().script(*times(httpx2.ReadTimeout("slow"), 3))
    with pytest.raises(LLMTimeout):
        await resilient(fake, sleeps=sleeps, max_retries=2).complete(request())
    assert len(fake.requests) == 3
    assert len(sleeps.calls) == 2
    assert 0 <= sleeps.calls[0] <= 0.5 and 0 <= sleeps.calls[1] <= 1.0  # full jitter ceilings


@pytest.mark.covers(ErrorCode.LLM_UNAVAILABLE)
@pytest.mark.parametrize(
    "fault", [error(500), error(502), error(503), httpx2.ConnectError("reset")]
)
async def test_server_errors_and_resets_are_retried(fault: object) -> None:
    fake = FakeOpenAI().script(fault, json_reply(ANSWER))  # type: ignore[arg-type]
    assert (await resilient(fake).complete(request())).parsed == ANSWER
    assert len(fake.requests) == 2


@pytest.mark.covers(ErrorCode.LLM_UNAVAILABLE)
async def test_primary_outage_falls_back_to_the_secondary_model() -> None:
    fake = FakeOpenAI().script(*times(error(503), 3), json_reply(ANSWER))
    response = await resilient(fake, fallback="fallback-model", max_retries=2).complete(request())
    assert fake.models == ["primary-model"] * 3 + ["fallback-model"]
    assert response.model == "fallback-model"


@pytest.mark.covers(ErrorCode.LLM_UNAVAILABLE)
async def test_both_models_down_raises_unavailable() -> None:
    fake = FakeOpenAI().script(*times(error(503), 4))
    with pytest.raises(LLMUnavailable):
        await resilient(fake, fallback="fallback-model", max_retries=1).complete(request())
    assert len(fake.requests) == 4


@pytest.mark.covers(ErrorCode.LLM_CIRCUIT_OPEN)
async def test_breaker_opens_fails_fast_then_half_opens_after_cooldown() -> None:
    now = [0.0]
    breakers = BreakerRegistry(failure_threshold=2, cooldown_s=30, clock=lambda: now[0])
    fake = FakeOpenAI().script(*times(error(503), 2))
    llm = resilient(fake, max_retries=1, breakers=breakers, clock=lambda: now[0])

    with pytest.raises(LLMUnavailable):
        await llm.complete(request())
    assert breakers["primary-model"].state is BreakerState.OPEN

    with pytest.raises(LLMCircuitOpen):
        await llm.complete(request())
    assert len(fake.requests) == 2  # the open breaker never reached the provider

    now[0] = 31.0  # cooldown over: one trial call is admitted and closes the breaker
    fake.script(json_reply(ANSWER))
    assert (await llm.complete(request())).parsed == ANSWER
    assert breakers["primary-model"].state is BreakerState.CLOSED


@pytest.mark.covers(ErrorCode.LLM_CIRCUIT_OPEN)
async def test_open_breaker_sends_traffic_straight_to_the_fallback() -> None:
    breakers = BreakerRegistry(failure_threshold=1, cooldown_s=30)
    fake = FakeOpenAI().script(error(503), json_reply(ANSWER), json_reply(ANSWER))
    llm = resilient(fake, fallback="fallback-model", max_retries=0, breakers=breakers)
    await llm.complete(request())  # primary fails once -> opens; fallback answers
    await llm.complete(request())  # primary is skipped entirely
    assert fake.models == ["primary-model", "fallback-model", "fallback-model"]


@pytest.mark.covers(ErrorCode.LLM_INVALID_OUTPUT)
async def test_schema_invalid_output_gets_exactly_one_repair() -> None:
    fake = FakeOpenAI().script(completion('{"explanation": "x"}'), json_reply(ANSWER))
    response = await resilient(fake).complete(request())
    assert response.parsed == ANSWER
    assert response.usage.calls == 2  # both calls are paid for and counted
    repair_prompt = fake.requests[1]["messages"][1]["content"]
    assert "severity: Field required" in repair_prompt
    assert '{"explanation": "x"}' not in repair_prompt  # the bad output is not echoed back


@pytest.mark.covers(ErrorCode.LLM_INVALID_OUTPUT)
@pytest.mark.parametrize("bad", ["not json at all", "", '{"explanation": 5}'])
async def test_still_invalid_after_repair_raises(bad: str) -> None:
    fake = FakeOpenAI().script(completion(bad), completion(bad))
    with pytest.raises(LLMInvalidOutput):
        await resilient(fake).complete(request())
    assert len(fake.requests) == 2


@pytest.mark.covers(ErrorCode.LLM_INVALID_OUTPUT)
async def test_truncated_output_is_not_repaired() -> None:
    fake = FakeOpenAI().script(completion('{"explan', finish_reason="length"))
    with pytest.raises(LLMInvalidOutput, match="truncated"):
        await resilient(fake).complete(request())
    assert len(fake.requests) == 1


@pytest.mark.covers(ErrorCode.LLM_REFUSAL)
@pytest.mark.parametrize(
    "reply",
    [completion(None, refusal="I can't help with that."),
     completion(None, finish_reason="content_filter")],
)  # fmt: skip
async def test_refusals_are_not_retried_or_repaired(reply: httpx2.Response) -> None:
    fake = FakeOpenAI().script(reply)
    with pytest.raises(LLMRefusal):
        await resilient(fake).complete(request())
    assert len(fake.requests) == 1


@pytest.mark.covers(ErrorCode.LLM_REQUEST_REJECTED)
@pytest.mark.parametrize("status", [400, 404, 409, 422])
async def test_client_errors_are_never_retried_and_do_not_trip_the_breaker(status: int) -> None:
    breakers = BreakerRegistry(failure_threshold=1, cooldown_s=30)
    fake = FakeOpenAI().script(error(status))
    with pytest.raises(LLMRequestRejected):
        await resilient(fake, breakers=breakers).complete(request())
    assert len(fake.requests) == 1
    assert breakers["primary-model"].state is BreakerState.CLOSED


@pytest.mark.covers(ErrorCode.LLM_AUTH_FAILED)
@pytest.mark.parametrize("status", [401, 403])
async def test_auth_failures_are_never_retried_and_leak_nothing(status: int) -> None:
    fake = FakeOpenAI().script(error(status))
    with pytest.raises(LLMAuthFailed) as exc:
        await resilient(fake, fallback="fallback-model").complete(request())
    assert len(fake.requests) == 1  # no fallback: auth is not an availability problem
    assert "sk-test" not in str(exc.value) and "fault injected" not in str(exc.value)
    assert (
        exc.value.to_info().message
        == "The AI service is temporarily unavailable. Please try again shortly."
    )


async def test_every_call_is_accounted_and_nothing_sensitive_is_logged() -> None:
    ledger = MemorySpendLedger()
    fake = FakeOpenAI().script(error(503), completion("{}"), json_reply(ANSWER))
    with capture_logs() as logs:
        response = await resilient(fake, ledger=ledger).complete(request())
    assert [c.outcome for c in ledger.calls] == ["LLM_UNAVAILABLE", "ok", "ok"]
    assert [c.attempt for c in ledger.calls] == [1, 2, 1]
    # 100 input tokens at $1/MTok + 20 output tokens at $4/MTok, twice.
    assert (
        response.usage.cost_usd
        == sum(c.cost_usd for c in ledger.calls)
        == 2 * (ledger.calls[1].cost_usd)
    )
    assert str(ledger.calls[1].cost_usd) == "0.00018"
    rendered = repr(logs)
    assert DOCUMENT_TEXT not in rendered and "sk-test" not in rendered


# --------------------------------------------------------------------------------------- #
# Part 2: the same faults inside a full run degrade items, never the run
# --------------------------------------------------------------------------------------- #
FAULTS = [
    pytest.param(httpx2.ReadTimeout("t"), ErrorCode.LLM_TIMEOUT,
                 marks=pytest.mark.covers(ErrorCode.LLM_TIMEOUT), id="timeout"),
    pytest.param(error(429, {"retry-after": "600"}), ErrorCode.LLM_RATE_LIMITED,
                 marks=pytest.mark.covers(ErrorCode.LLM_RATE_LIMITED), id="429"),
    pytest.param(error(503), ErrorCode.LLM_UNAVAILABLE,
                 marks=pytest.mark.covers(ErrorCode.LLM_UNAVAILABLE), id="503"),
    pytest.param(error(401), ErrorCode.LLM_AUTH_FAILED,
                 marks=pytest.mark.covers(ErrorCode.LLM_AUTH_FAILED), id="401"),
    pytest.param(error(400), ErrorCode.LLM_REQUEST_REJECTED,
                 marks=pytest.mark.covers(ErrorCode.LLM_REQUEST_REJECTED), id="400"),
    pytest.param(completion(None, refusal="no"), ErrorCode.LLM_REFUSAL,
                 marks=pytest.mark.covers(ErrorCode.LLM_REFUSAL), id="refusal"),
    pytest.param(completion("garbage"), ErrorCode.LLM_INVALID_OUTPUT,
                 marks=pytest.mark.covers(ErrorCode.LLM_INVALID_OUTPUT), id="invalid"),
]  # fmt: skip


@pytest.mark.parametrize(("fault", "code"), FAULTS)
async def test_analyst_fault_sends_the_item_to_human_review(
    db_url: str, fault: object, code: ErrorCode
) -> None:
    fake = FakeOpenAI().script(*times(fault, 8))  # type: ignore[arg-type]
    llm = RoutingLLM(extract=FactfulLLM(truth=demo(PRICE).truth), rest=resilient(fake))
    async with open_service(db_url, llm) as (svc, _store):
        run_id, status = await run_to_pause(svc, PRICE)
        state = await svc.get_state(run_id)
    assert status is RunStatus.AWAITING_APPROVAL
    (item,) = state.review_items
    assert item.status is ReviewItemStatus.NEEDS_HUMAN_REVIEW
    assert code.value in (item.failure_reason or "")
    assert [(e.node, e.scope, e.error.code) for e in state.errors] == [
        ("analyst", ErrorScope.DISCREPANCY, code)
    ]


@pytest.mark.covers(ErrorCode.LLM_CIRCUIT_OPEN)
async def test_breaker_protects_the_provider_during_a_run(db_url: str) -> None:
    fake = FakeOpenAI().script(*times(error(503), 20))
    analyst = resilient(fake, threshold=2, max_retries=1)
    llm = RoutingLLM(extract=FactfulLLM(truth=demo(MULTI).truth), rest=analyst)
    async with open_service(db_url, llm) as (svc, _store):
        run_id, status = await run_to_pause(svc, MULTI)
        state = await svc.get_state(run_id)
    assert status is RunStatus.AWAITING_APPROVAL
    codes = {e.error.code for e in state.errors}
    assert ErrorCode.LLM_CIRCUIT_OPEN in codes
    # Without a breaker: 3 items x 2 attempts = 6 calls. Calls already in flight when it
    # opens still complete (the items run concurrently), but no new ones start.
    assert len(fake.requests) < 6
    assert all(i.status is ReviewItemStatus.NEEDS_HUMAN_REVIEW for i in state.review_items)
