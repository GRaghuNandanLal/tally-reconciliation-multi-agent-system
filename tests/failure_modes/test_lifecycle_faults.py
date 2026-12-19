"""Run lifecycle faults: crashes, bad decisions, unknown runs, out-of-order actions and
cancellation. Each fails with a typed error and leaves the audit chain intact."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from uuid import uuid4

import pytest
from pydantic import ValidationError

from tally_recon.errors import (
    ErrorCode,
    InputValidationError,
    RunCancelledError,
    RunNotFoundError,
    RunStateConflictError,
)
from tally_recon.llm.budget import LLMCallRecord
from tally_recon.observability import NodeSpan
from tally_recon.schemas.common import RecommendedAction
from tally_recon.schemas.review import DecisionInput, ReviewerChoice
from tally_recon.schemas.run import RunEventType, RunStatus
from tests.fakes import FactfulLLM
from tests.support import (
    PRICE,
    assert_audit_intact,
    decide_all,
    demo,
    event_types,
    open_service,
    run_to_pause,
    uploads,
)


@dataclass
class RecordingTracer:
    spans: list[NodeSpan] = field(default_factory=list)
    calls: list[LLMCallRecord] = field(default_factory=list)
    flushes: int = 0

    async def node(self, span: NodeSpan) -> None:
        self.spans.append(span)

    async def llm_call(self, call: LLMCallRecord) -> None:
        self.calls.append(call)

    async def flush(self) -> None:
        self.flushes += 1

    async def aclose(self) -> None:
        pass


def llm() -> FactfulLLM:
    return FactfulLLM(truth=demo(PRICE).truth)


@pytest.mark.covers(ErrorCode.INTERNAL_ERROR)
async def test_unexpected_exception_fails_the_run_traced_and_audited(db_url: str) -> None:
    tracer = RecordingTracer()
    crashing = FactfulLLM(truth=demo(PRICE).truth, crash=KeyError("/srv/app/secret.py"))
    async with open_service(db_url, crashing, tracer=tracer) as (svc, store):
        run_id, status = await run_to_pause(svc, PRICE)
        events = await store.list_events(run_id)
        audit = await assert_audit_intact(store, run_id)
    assert status is RunStatus.FAILED
    assert events[-1].error is not None and events[-1].error.code is ErrorCode.INTERNAL_ERROR
    assert "secret" not in events[-1].model_dump_json()
    assert audit[-1] == "extraction:failed"
    assert [(s.node, s.status) for s in tracer.spans] == [
        ("intake", "completed"),
        ("extraction", "failed"),
    ]
    assert tracer.spans[-1].error_code == "INTERNAL_ERROR"
    assert tracer.flushes == 1  # flushed even though the run failed


@pytest.mark.covers(ErrorCode.REQUEST_VALIDATION_FAILED)
async def test_duplicate_document_slots_are_rejected_before_a_run_exists(db_url: str) -> None:
    files = uploads(PRICE)
    twice = [*files, files[0]]
    async with open_service(db_url, llm()) as (svc, store):
        with pytest.raises(InputValidationError) as exc:
            await svc.submit(twice)
        assert await store.runs_with_status(RunStatus.RUNNING) == []
    assert exc.value.field_errors == {"files": "One file per document type."}


@pytest.mark.covers(ErrorCode.REQUEST_VALIDATION_FAILED)
async def test_decision_for_an_unknown_item_is_rejected(db_url: str) -> None:
    async with open_service(db_url, llm()) as (svc, store):
        run_id, _ = await run_to_pause(svc, PRICE)
        bogus = DecisionInput(discrepancy_id="d_0000000000000000", choice=ReviewerChoice.APPROVE)
        with pytest.raises(InputValidationError) as exc:
            await svc.record_decision(run_id, bogus, reviewer="anon-7f3a")
        assert await store.list_decisions(run_id) == []
    assert exc.value.field_errors == {"discrepancy_id": "No such item in this run."}


@pytest.mark.covers(ErrorCode.REQUEST_VALIDATION_FAILED)
def test_override_without_a_comment_is_rejected_by_the_schema() -> None:
    with pytest.raises(ValidationError, match="a comment is required"):
        DecisionInput(
            discrepancy_id="d_0000000000000000",
            choice=ReviewerChoice.OVERRIDE,
            override_action=RecommendedAction.HOLD,
        )


@pytest.mark.covers(ErrorCode.RUN_NOT_FOUND)
async def test_unknown_run_ids_raise_not_found(db_url: str) -> None:
    decision = DecisionInput(discrepancy_id="d_0000000000000000", choice=ReviewerChoice.APPROVE)
    async with open_service(db_url, llm()) as (svc, _store):
        with pytest.raises(RunNotFoundError):
            await svc.get_state(uuid4())
        with pytest.raises(RunNotFoundError):
            await svc.record_decision(uuid4(), decision, reviewer="anon-7f3a")
        with pytest.raises(RunNotFoundError):
            await svc.execute(uuid4(), uploads(PRICE))


@pytest.mark.covers(ErrorCode.RUN_STATE_CONFLICT)
async def test_out_of_order_actions_conflict(db_url: str) -> None:
    async with open_service(db_url, llm()) as (svc, store):
        run_id, _ = await run_to_pause(svc, PRICE)
        with pytest.raises(RunStateConflictError):
            await svc.execute(run_id, uploads(PRICE))  # already executed
        with pytest.raises(RunStateConflictError):
            await svc.finalize(run_id)  # not every item decided yet
        await decide_all(svc, run_id)
        assert await svc.finalize(run_id) is RunStatus.COMPLETED
        with pytest.raises(RunStateConflictError):
            await svc.finalize(run_id)  # a second finalize does not re-run the tail
        await assert_audit_intact(store, run_id)
        assert (await event_types(store, run_id)).count(RunEventType.RUN_COMPLETED) == 1


@pytest.mark.covers(ErrorCode.RUN_CANCELLED)
async def test_cancelling_a_running_run(db_url: str) -> None:
    slow = FactfulLLM(truth=demo(PRICE).truth, delay_s=5)
    async with open_service(db_url, slow) as (svc, store):
        submitted = await svc.submit(uploads(PRICE))
        svc.start(submitted.run_id, uploads(PRICE))
        await asyncio.sleep(0.2)
        assert await svc.cancel(submitted.run_id, actor="user:anon-7f3a")
        assert await store.get_run_status(submitted.run_id) is RunStatus.CANCELLED
        assert (await event_types(store, submitted.run_id))[-1] is RunEventType.RUN_CANCELLED
        records = await store.list_audit(submitted.run_id)
        assert (records[-1].node, records[-1].action, records[-1].actor) == (
            "service", "cancelled", "user:anon-7f3a",
        )  # fmt: skip
        await assert_audit_intact(store, submitted.run_id)
        assert not await svc.cancel(submitted.run_id)  # nothing left to cancel
        resubmitted = await svc.submit(uploads(PRICE))
    assert not resubmitted.reused  # a cancelled run does not block the same documents


@pytest.mark.covers(ErrorCode.RUN_CANCELLED)
async def test_cancelling_while_awaiting_approval_blocks_later_decisions(db_url: str) -> None:
    async with open_service(db_url, llm()) as (svc, store):
        run_id, _ = await run_to_pause(svc, PRICE)
        item = (await svc.get_state(run_id)).review_items[0]
        assert await svc.cancel(run_id, actor="user:anon-7f3a")
        decision = DecisionInput(discrepancy_id=item.discrepancy.id, choice=ReviewerChoice.APPROVE)
        with pytest.raises(RunCancelledError):
            await svc.record_decision(run_id, decision, reviewer="anon-7f3a")
        with pytest.raises(RunCancelledError):
            await svc.finalize(run_id)
        audit = await assert_audit_intact(store, run_id)
    assert audit[-1] == "service:cancelled"
