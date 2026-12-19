"""The LangGraph run end to end on demo sets: real PDFs, real SQLite checkpointer and
migrated database, a fact-faithful fake LLM. Covers the approval interrupt, resume after
a restart, the single revision, degraded paths, failure, cancellation and idempotency."""

from __future__ import annotations

import asyncio
from uuid import UUID

import pytest
from sqlalchemy import inspect, text

from tally_recon import service as service_module
from tally_recon.errors import (
    DatabaseUnavailableError,
    ErrorCode,
    InputValidationError,
    LLMUnavailable,
    RunStateConflictError,
)
from tally_recon.graph.checkpoint import postgres_dsn, schema_types
from tally_recon.persistence.db import create_engine
from tally_recon.schemas.common import RecommendedAction
from tally_recon.schemas.matching import DiscrepancyType
from tally_recon.schemas.review import DecisionInput, FinalOutcome, ReviewerChoice, ReviewItemStatus
from tally_recon.schemas.run import ErrorScope, RunEventType, RunState, RunStatus
from tally_recon.service import reviewer_actor
from tests.fakes import FactfulLLM, schemas_requested
from tests.support import (
    CLEAN,
    INJECTION,
    MULTI,
    PRICE,
    SHORT,
    assert_audit_intact,
    decide_all,
    demo,
    event_types,
    open_service,
    run_to_pause,
    uploads,
)

C = ReviewerChoice


# --------------------------------------------------------------------------------------- #
# Happy paths
# --------------------------------------------------------------------------------------- #
async def test_clean_set_completes_without_human_review(db_url: str) -> None:
    llm = FactfulLLM(truth=demo(CLEAN).truth)
    async with open_service(db_url, llm) as (svc, store):
        run_id, status = await run_to_pause(svc, CLEAN)
        state = await svc.get_state(run_id)
        assert status is RunStatus.COMPLETED and state.status is RunStatus.COMPLETED
        assert state.review_items == () and state.email_draft is None and state.errors == ()
        assert state.summary == "Clean three-way match: no exceptions."
        assert "LLMExceptionAnalysis" not in schemas_requested(llm)
        assert (await event_types(store, run_id))[-1] is RunEventType.RUN_COMPLETED
        assert await assert_audit_intact(store, run_id) == [
            "service:run_created", "intake:completed", "extraction:completed",
            "matching:completed", "finalize:completed",
        ]  # fmt: skip
        (fingerprint,) = await store.invoice_history()
        assert fingerprint.invoice_number == demo(CLEAN).truth.invoice.invoice_number


async def test_exception_pauses_and_resumes_after_a_restart(db_url: str) -> None:
    llm = FactfulLLM(truth=demo(PRICE).truth, action=RecommendedAction.REQUEST_CREDIT_NOTE)
    async with open_service(db_url, llm) as (svc, store):
        run_id, status = await run_to_pause(svc, PRICE)
        assert status is RunStatus.AWAITING_APPROVAL
        assert RunEventType.AWAITING_APPROVAL in await event_types(store, run_id)

    # A new process: new engine, new checkpointer connection, same database.
    async with open_service(db_url, llm) as (svc, store):
        state = await svc.get_state(run_id)
        (item,) = state.review_items
        assert item.discrepancy.type is DiscrepancyType.PRICE_VARIANCE
        assert item.status is ReviewItemStatus.VERIFIED and item.analysis is not None
        await decide_all(svc, run_id)
        assert await svc.finalize(run_id) is RunStatus.COMPLETED

        final = await svc.get_state(run_id)
        assert [d.outcome for d in final.decisions] == [FinalOutcome.CREDIT_NOTE_REQUESTED]
        assert final.email_draft is not None and final.email_draft.generated_by == "llm"
        assert final.email_draft.status == "draft"
        assert (
            final.summary
            == "1 exception(s) reviewed: 1 credit note requested. Vendor email drafted."
        )
        trail = await assert_audit_intact(store, run_id)
        assert trail[-4:] == [
            "approval:decision_approve", "approval_gate:completed",
            "communicate:completed", "finalize:completed",
        ]  # fmt: skip
        user_records = [r for r in await store.list_audit(run_id) if r.node == "approval"]
        assert user_records[0].actor == "user:anon-7f3a"


async def test_failed_verification_gets_exactly_one_revision(db_url: str) -> None:
    llm = FactfulLLM(truth=demo(MULTI).truth, bad_first_attempt=True)
    async with open_service(db_url, llm) as (svc, store):
        run_id, _ = await run_to_pause(svc, MULTI)
        state = await svc.get_state(run_id)
        assert len(state.review_items) == 3
        assert all(i.status is ReviewItemStatus.VERIFIED for i in state.review_items)
        assert all(i.analysis is not None and i.analysis.attempt == 2 for i in state.review_items)
        assert schemas_requested(llm).count("LLMExceptionAnalysis") == 6
        trail = await assert_audit_intact(store, run_id)
        assert trail.count("analyze:completed") == 2 and trail.count("verify:completed") == 2


async def test_twice_failed_analysis_goes_to_human_review_with_facts_only(db_url: str) -> None:
    llm = FactfulLLM(truth=demo(SHORT).truth, always_bad=True)
    async with open_service(db_url, llm) as (svc, _store):
        run_id, _ = await run_to_pause(svc, SHORT)
        (item,) = (await svc.get_state(run_id)).review_items
        assert item.status is ReviewItemStatus.NEEDS_HUMAN_REVIEW and item.analysis is None
        assert "98765.43" not in item.model_dump_json()  # the unverified prose is never shown
        assert schemas_requested(llm).count("LLMExceptionAnalysis") == 2  # one revision only

        with pytest.raises(InputValidationError):
            await decide_all(svc, run_id, C.APPROVE)
        await decide_all(svc, run_id, C.OVERRIDE, override_action=RecommendedAction.HOLD,
                         comment="Waiting for the missing pallet")  # fmt: skip
        assert await svc.finalize(run_id) is RunStatus.COMPLETED
        final = await svc.get_state(run_id)
        assert final.decisions[0].comment == "Waiting for the missing pallet"
        assert final.email_draft is not None
        assert "missing pallet" not in final.email_draft.body  # internal comments stay internal


async def test_analyst_outage_degrades_the_item_not_the_run(db_url: str) -> None:
    llm = FactfulLLM(truth=demo(PRICE).truth, analysis_error=LLMUnavailable("503"))
    async with open_service(db_url, llm) as (svc, store):
        run_id, status = await run_to_pause(svc, PRICE)
        state = await svc.get_state(run_id)
        assert status is RunStatus.AWAITING_APPROVAL
        (item,) = state.review_items
        assert item.status is ReviewItemStatus.NEEDS_HUMAN_REVIEW
        assert "LLM_UNAVAILABLE" in (item.failure_reason or "")
        (error,) = state.errors
        assert (error.node, error.scope, error.ref) == (
            "analyst",
            ErrorScope.DISCREPANCY,
            item.discrepancy.id,
        )
        assert schemas_requested(llm).count("LLMExceptionAnalysis") == 1  # no revision for outages
        assert RunEventType.NODE_DEGRADED in await event_types(store, run_id)
        assert "analyze:completed_with_errors" in await assert_audit_intact(store, run_id)


async def test_dismissing_everything_completes_without_an_email(db_url: str) -> None:
    async with open_service(db_url, FactfulLLM(truth=demo(MULTI).truth)) as (svc, _store):
        run_id, _ = await run_to_pause(svc, MULTI)
        await decide_all(svc, run_id, C.REJECT)
        assert await svc.finalize(run_id) is RunStatus.COMPLETED
        final = await svc.get_state(run_id)
        assert final.email_draft is None
        assert final.summary == "3 exception(s) reviewed: 3 dismissed."


async def test_email_outage_falls_back_to_the_template(db_url: str) -> None:
    llm = FactfulLLM(truth=demo(SHORT).truth, email_error=LLMUnavailable("down"))
    async with open_service(db_url, llm) as (svc, _store):
        run_id, _ = await run_to_pause(svc, SHORT)
        await decide_all(svc, run_id)
        assert await svc.finalize(run_id) is RunStatus.COMPLETED
        final = await svc.get_state(run_id)
        assert final.email_draft is not None and final.email_draft.generated_by == "template"
        assert [(e.node, e.ref) for e in final.errors] == [("communication", "email")]


async def test_injection_findings_are_never_sent_to_the_vendor(db_url: str) -> None:
    llm = FactfulLLM(truth=demo(INJECTION).truth, action=RecommendedAction.HOLD)
    async with open_service(db_url, llm) as (svc, _store):
        run_id, _ = await run_to_pause(svc, INJECTION)
        state = await svc.get_state(run_id)
        types = {i.discrepancy.type: i.discrepancy.id for i in state.review_items}
        assert set(types) == {
            DiscrepancyType.SUSPECTED_PROMPT_INJECTION,
            DiscrepancyType.PRICE_VARIANCE,
        }
        await decide_all(svc, run_id)
        await svc.finalize(run_id)
        final = await svc.get_state(run_id)
        assert final.email_draft is not None
        assert final.email_draft.discrepancy_ids == (types[DiscrepancyType.PRICE_VARIANCE],)


async def test_completed_invoices_feed_duplicate_detection(
    db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with open_service(db_url, FactfulLLM(truth=demo(CLEAN).truth)) as (svc, _store):
        await run_to_pause(svc, CLEAN)
    # Same documents after a pipeline upgrade: a new run, and the first is now history.
    monkeypatch.setattr(service_module, "PIPELINE_VERSION", "next")
    async with open_service(db_url, FactfulLLM(truth=demo(CLEAN).truth)) as (svc, _store):
        run_id, status = await run_to_pause(svc, CLEAN)
        assert status is RunStatus.AWAITING_APPROVAL
        (item,) = (await svc.get_state(run_id)).review_items
        assert item.discrepancy.type is DiscrepancyType.DUPLICATE_INVOICE


# --------------------------------------------------------------------------------------- #
# Failure, lifecycle and guard rails
# --------------------------------------------------------------------------------------- #
async def test_unexpected_crash_fails_the_run_with_a_safe_message(db_url: str) -> None:
    llm = FactfulLLM(truth=demo(PRICE).truth, crash=RuntimeError("secret internals"))
    async with open_service(db_url, llm) as (svc, store):
        run_id, status = await run_to_pause(svc, PRICE)
        assert status is RunStatus.FAILED
        state = await svc.get_state(run_id)
        assert state.errors[-1].error.code is ErrorCode.INTERNAL_ERROR
        assert "secret" not in state.model_dump_json()
        events = await store.list_events(run_id)
        assert events[-1].type is RunEventType.RUN_FAILED and events[-1].node == "extraction"
        assert all("secret" not in e.model_dump_json() for e in events)
        assert (await assert_audit_intact(store, run_id))[-1] == "extraction:failed"
        with pytest.raises(RunStateConflictError):
            await svc.finalize(run_id)


async def test_missing_uploads_fail_the_run_instead_of_hanging(db_url: str) -> None:
    async with open_service(db_url, FactfulLLM()) as (svc, _store):
        submitted = await svc.submit(uploads(PRICE))
        assert await svc.execute(submitted.run_id, []) is RunStatus.FAILED


async def test_decision_guard_rails(db_url: str) -> None:
    async with open_service(db_url, FactfulLLM(truth=demo(MULTI).truth)) as (svc, store):
        run_id, _ = await run_to_pause(svc, MULTI)
        items = (await svc.get_state(run_id)).review_items

        with pytest.raises(InputValidationError):
            await svc.record_decision(
                run_id, DecisionInput(discrepancy_id="d_" + "0" * 16, choice=C.REJECT), reviewer="r"
            )
        first = DecisionInput(discrepancy_id=items[0].discrepancy.id, choice=C.REJECT)
        await svc.record_decision(run_id, first, reviewer="r")
        with pytest.raises(RunStateConflictError) as missing:
            await svc.finalize(run_id)
        assert "2 item(s) still need a decision" in missing.value.to_info().message
        assert await store.get_run_status(run_id) is RunStatus.AWAITING_APPROVAL

        # A decision can be changed until the run is finalized; the last one wins.
        await decide_all(svc, run_id, C.APPROVE)
        assert await svc.finalize(run_id) is RunStatus.COMPLETED
        assert {d.choice for d in (await svc.get_state(run_id)).decisions} == {C.APPROVE}
        with pytest.raises(RunStateConflictError):
            await svc.finalize(run_id)
        with pytest.raises(RunStateConflictError):
            await svc.record_decision(run_id, first, reviewer="r")


async def test_identical_documents_reuse_the_run(db_url: str) -> None:
    async with open_service(db_url, FactfulLLM(truth=demo(CLEAN).truth)) as (svc, store):
        first = await svc.submit(uploads(CLEAN))
        again = await svc.submit(list(reversed(uploads(CLEAN))))
        assert (again.run_id, again.reused, first.reused) == (first.run_id, True, False)
        await svc.execute(first.run_id, uploads(CLEAN))
        with pytest.raises(RunStateConflictError):
            await svc.execute(first.run_id, uploads(CLEAN))
        await store.set_run_status(first.run_id, RunStatus.FAILED)
        fresh = await svc.submit(uploads(CLEAN))
        assert fresh.run_id != first.run_id and not fresh.reused


async def test_duplicate_document_types_are_rejected(db_url: str) -> None:
    async with open_service(db_url, FactfulLLM()) as (svc, _store):
        with pytest.raises(InputValidationError):
            await svc.submit([*uploads(CLEAN), uploads(CLEAN)[0]])


async def test_runs_cut_off_by_a_restart_are_marked_interrupted(db_url: str) -> None:
    async with open_service(db_url, FactfulLLM(truth=demo(PRICE).truth)) as (svc, store):
        submitted = await svc.submit(uploads(PRICE))
        paused, _ = await run_to_pause(svc, SHORT)
        assert await svc.recover_after_restart() == [submitted.run_id]
        assert await store.get_run_status(submitted.run_id) is RunStatus.INTERRUPTED
        assert await store.get_run_status(paused) is RunStatus.AWAITING_APPROVAL
        assert not (await svc.submit(uploads(PRICE))).reused  # resubmitting starts afresh


async def test_cancel_stops_a_running_run(db_url: str) -> None:
    llm = FactfulLLM(truth=demo(PRICE).truth, delay_s=30)
    async with open_service(db_url, llm) as (svc, store):
        submitted = await svc.submit(uploads(PRICE))
        task = svc.start(submitted.run_id, uploads(PRICE))
        for _ in range(200):
            if llm.requests:
                break
            await asyncio.sleep(0.01)
        assert await svc.cancel(submitted.run_id) is True
        assert task.cancelled()
        assert await store.get_run_status(submitted.run_id) is RunStatus.CANCELLED
        assert (await event_types(store, submitted.run_id))[-1] is RunEventType.RUN_CANCELLED
        assert await svc.cancel(submitted.run_id) is False


async def stored_bytes(db_url: str) -> bytes:
    """Every value in every table (checkpoints included), as bytes, on either database."""
    engine = create_engine(db_url)
    chunks: list[bytes] = []
    try:
        async with engine.connect() as conn:
            tables = await conn.run_sync(lambda sync: inspect(sync).get_table_names())
            for table in tables:
                rows = await conn.execute(text(f'SELECT * FROM "{table}"'))  # noqa: S608 - names from the inspector
                for row in rows:
                    for value in row:
                        if isinstance(value, bytes | bytearray | memoryview):
                            chunks.append(bytes(value))
                        elif value is not None:
                            chunks.append(str(value).encode())
    finally:
        await engine.dispose()
    return b"\n".join(chunks)


async def test_raw_pdf_bytes_are_never_persisted(db_url: str) -> None:
    async with open_service(db_url, FactfulLLM(truth=demo(PRICE).truth)) as (svc, _store):
        await run_to_pause(svc, PRICE)
    stored = await stored_bytes(db_url)
    assert len(stored) > 10_000  # the run's state really is in there
    assert b"%PDF" not in stored
    for upload in uploads(PRICE):
        assert upload.data[200:264] not in stored


def test_checkpoint_allowlist_covers_the_state_types() -> None:
    names = {t.__name__ for t in schema_types()}
    assert {"RunState", "ReviewItem", "Discrepancy", "ErrorInfo", "RunStatus"} <= names


def test_postgres_dsn_drops_the_sqlalchemy_driver() -> None:
    dsn = postgres_dsn("postgresql+psycopg://u:p@db:5432/app")
    assert dsn == "postgresql://u:p@db:5432/app"


@pytest.mark.parametrize(
    ("reviewer", "actor"),
    [("anon-1", "user:anon-1"), ("a b<c>", "user:a-b-c-"), ("", "user:unknown")],
)
def test_reviewer_actor_is_sanitised(reviewer: str, actor: str) -> None:
    assert reviewer_actor(reviewer) == actor


def test_run_state_is_a_plain_model() -> None:
    assert RunState.model_fields["errors"].default == ()


async def test_concurrent_identical_submit_returns_the_winner(
    db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with open_service(db_url, FactfulLLM()) as (svc, store):
        winner = await svc.submit(uploads(CLEAN))
        real_find = store.find_active_run
        calls = 0

        async def stale_first_read(key: str) -> tuple[UUID, RunStatus] | None:
            nonlocal calls
            calls += 1
            return None if calls == 1 else await real_find(key)  # lost the race

        monkeypatch.setattr(store, "find_active_run", stale_first_read)
        loser = await svc.submit(uploads(CLEAN))
        assert (loser.run_id, loser.reused) == (winner.run_id, True)


async def test_database_outage_mid_run_fails_the_run(
    db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with open_service(db_url, FactfulLLM(truth=demo(PRICE).truth)) as (svc, store):
        real_history = store.invoice_history

        async def outage(**kwargs: object) -> object:
            raise DatabaseUnavailableError("connection reset")

        monkeypatch.setattr(store, "invoice_history", outage)
        run_id, status = await run_to_pause(svc, PRICE)
        monkeypatch.setattr(store, "invoice_history", real_history)
        assert status is RunStatus.FAILED
        events = await store.list_events(run_id)
        assert events[-1].type is RunEventType.RUN_FAILED
        assert events[-1].error is not None
        assert events[-1].error.code is ErrorCode.DB_UNAVAILABLE


async def test_store_failure_outside_nodes_is_contained(
    db_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with open_service(db_url, FactfulLLM(truth=demo(PRICE).truth)) as (svc, store):
        submitted = await svc.submit(uploads(PRICE))

        async def down(*args: object, **kwargs: object) -> None:
            raise DatabaseUnavailableError("down")

        monkeypatch.setattr(store, "append_audit", down)
        monkeypatch.setattr(store, "set_run_status", down)
        # Nothing escapes; the run stays RUNNING and startup recovery will mark it interrupted.
        assert await svc.execute(submitted.run_id, uploads(PRICE)) is RunStatus.RUNNING
