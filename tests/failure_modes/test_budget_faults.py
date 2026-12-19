"""Token, time and money budgets: refused before any provider call, never costing anything.

The end-to-end tests also prove the per-run budget (a ContextVar set by the service)
reaches LLM calls made inside LangGraph nodes.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

import pytest

from tally_recon import service as service_module
from tally_recon.errors import (
    DailySpendCapExceeded,
    ErrorCode,
    LLMRateLimited,
    LLMUnavailable,
    RunTimeBudgetExceeded,
    RunTokenBudgetExceeded,
)
from tally_recon.llm.base import LLMRequest
from tally_recon.llm.budget import LLMCallRecord, MemorySpendLedger, RunBudget, budget_scope
from tally_recon.persistence.store import Store
from tally_recon.schemas.common import DocumentType
from tally_recon.schemas.llm import LLMExceptionAnalysis
from tally_recon.schemas.review import ReviewItemStatus
from tally_recon.schemas.run import RunEventType, RunStatus
from tally_recon.service import RunLimits
from tests.failure_modes.fake_openai import FakeOpenAI, Sleeps, error, json_reply, resilient
from tests.failure_modes.test_llm_faults import ANSWER
from tests.fakes import FactfulLLM
from tests.support import (
    PRICE,
    assert_all_documents_failed_with,
    assert_audit_intact,
    demo,
    open_service,
    run_to_pause,
)

REQUEST = LLMRequest(schema=LLMExceptionAnalysis, system="s" * 300, user="u" * 300, node="analyst")


def spent(cost: str) -> LLMCallRecord:
    return LLMCallRecord(
        run_id=None, node="analyst", model="m", outcome="ok", attempt=1, input_tokens=1,
        output_tokens=1, cost_usd=Decimal(cost), latency_ms=1, at=datetime.now(UTC),
    )  # fmt: skip


@pytest.mark.covers(ErrorCode.BUDGET_RUN_TOKENS)
async def test_token_budget_is_reserved_before_the_call() -> None:
    fake = FakeOpenAI()  # no replies scripted: any request would fail the test
    budget = RunBudget.start(uuid4(), token_limit=1000, timeout_s=60)
    with budget_scope(budget), pytest.raises(RunTokenBudgetExceeded):
        await resilient(fake).complete(REQUEST)  # 200 estimated input + 4000 output > 1000
    assert fake.requests == [] and budget.tokens_used == 0 and budget._reserved == 0


@pytest.mark.covers(ErrorCode.BUDGET_RUN_TOKENS)
async def test_run_over_token_budget_degrades_every_llm_item(db_url: str) -> None:
    fake = FakeOpenAI()
    async with open_service(
        db_url, resilient(fake), run_limits=RunLimits(token_budget=1000, timeout_s=60)
    ) as (svc, _store):
        run_id, status = await run_to_pause(svc, PRICE)
        state = await svc.get_state(run_id)
    assert fake.requests == []  # nothing was spent
    assert status is RunStatus.AWAITING_APPROVAL  # the human still gets the run
    assert_all_documents_failed_with(state, ErrorCode.BUDGET_RUN_TOKENS)


@pytest.mark.covers(ErrorCode.BUDGET_RUN_TIME)
async def test_expired_deadline_refuses_new_calls() -> None:
    fake = FakeOpenAI()
    expired = RunBudget.start(None, token_limit=10**6, timeout_s=-1)
    with budget_scope(expired), pytest.raises(RunTimeBudgetExceeded):
        await resilient(fake).complete(REQUEST)
    assert fake.requests == []


@pytest.mark.covers(ErrorCode.BUDGET_RUN_TIME)
async def test_backoff_never_sleeps_past_the_deadline() -> None:
    now = [0.0]
    sleeps = Sleeps()
    fake = FakeOpenAI().script(error(429, {"retry-after": "30"}))
    budget = RunBudget.start(None, token_limit=10**6, timeout_s=20, clock=lambda: now[0])
    with budget_scope(budget), pytest.raises(LLMRateLimited):
        await resilient(fake, sleeps=sleeps, clock=lambda: now[0]).complete(REQUEST)
    assert sleeps.calls == []  # waiting 30 s would overrun the 20 s left: fail now


@pytest.mark.covers(ErrorCode.BUDGET_RUN_TIME)
async def test_per_call_timeout_shrinks_to_the_time_left() -> None:
    seen: list[float] = []

    class Recording:
        async def complete(self, **kwargs: object) -> object:
            seen.append(kwargs["timeout_s"])  # type: ignore[arg-type]
            raise LLMUnavailable("stop here")

    llm = resilient(FakeOpenAI(), max_retries=0, provider=Recording())
    two_seconds_left = RunBudget.start(None, token_limit=10**6, timeout_s=2)
    with budget_scope(two_seconds_left), pytest.raises(LLMUnavailable):
        await llm.complete(REQUEST)
    assert 0 < seen[0] <= 2  # not the 5 s call timeout


@pytest.mark.covers(ErrorCode.BUDGET_RUN_TIME)
async def test_run_past_its_deadline_degrades_llm_items(db_url: str) -> None:
    fake = FakeOpenAI()
    async with open_service(db_url, resilient(fake), run_limits=RunLimits(timeout_s=0.000001)) as (
        svc,
        _store,
    ):
        run_id, status = await run_to_pause(svc, PRICE)
        state = await svc.get_state(run_id)
    assert fake.requests == [] and status is RunStatus.AWAITING_APPROVAL
    assert_all_documents_failed_with(state, ErrorCode.BUDGET_RUN_TIME)


@pytest.mark.covers(ErrorCode.BUDGET_RUN_TIME)
async def test_hard_backstop_fails_a_hung_run(db_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_module, "BACKSTOP_GRACE_S", 0.0)
    hung = FactfulLLM(truth=demo(PRICE).truth, delay_s=30)  # ignores the cooperative deadline
    async with open_service(db_url, hung, run_limits=RunLimits(timeout_s=0.3)) as (svc, store):
        run_id, status = await run_to_pause(svc, PRICE)
        events = await store.list_events(run_id)
        audit = await assert_audit_intact(store, run_id)
    assert status is RunStatus.FAILED
    assert audit[-1] == "service:timed_out"
    assert events[-1].type is RunEventType.RUN_FAILED
    assert events[-1].error is not None and events[-1].error.code is ErrorCode.BUDGET_RUN_TIME


@pytest.mark.covers(ErrorCode.BUDGET_DAILY_SPEND)
async def test_daily_cap_counts_worst_case_cost_before_calling() -> None:
    ledger = MemorySpendLedger()
    await ledger.record_llm_call(spent("0.99"))
    budget = RunBudget.start(None, token_limit=10**6, timeout_s=60)
    fake = FakeOpenAI()
    with budget_scope(budget), pytest.raises(DailySpendCapExceeded):
        # worst case: 200 in x $1/MTok + 4000 out x $4/MTok = $0.0162 > $0.01 left
        await resilient(fake, ledger=ledger, daily_cap="1.00").complete(REQUEST)
    assert fake.requests == [] and budget._reserved == 0  # the reservation was released


@pytest.mark.covers(ErrorCode.BUDGET_DAILY_SPEND)
async def test_yesterdays_spend_does_not_count() -> None:
    ledger = MemorySpendLedger()
    await ledger.record_llm_call(replace(spent("5.00"), at=datetime(2020, 1, 1, tzinfo=UTC)))
    fake = FakeOpenAI().script(json_reply(ANSWER))
    await resilient(fake, ledger=ledger, daily_cap="1.00").complete(REQUEST)
    assert len(fake.requests) == 1


@pytest.mark.covers(ErrorCode.BUDGET_DAILY_SPEND)
async def test_database_ledger_enforces_the_cap_across_runs(db_url: str, store: Store) -> None:
    await store.record_llm_call(spent("1.995"))
    assert await store.spend_since(datetime(2000, 1, 1, tzinfo=UTC)) == Decimal("1.995")
    fake = FakeOpenAI()
    llm = resilient(fake, ledger=store, daily_cap="2.00")
    async with open_service(db_url, llm, store=store) as (svc, _):
        run_id, status = await run_to_pause(svc, PRICE)
        state = await svc.get_state(run_id)
    assert fake.requests == [] and status is RunStatus.AWAITING_APPROVAL
    assert_all_documents_failed_with(state, ErrorCode.BUDGET_DAILY_SPEND)
    assert all(i.status is ReviewItemStatus.NEEDS_HUMAN_REVIEW for i in state.review_items)
    assert state.documents[DocumentType.INVOICE].error is None  # intake itself was fine
