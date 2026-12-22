"""Store against a real migrated SQLite database: append-only audit, idempotency, events."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, OperationalError, ProgrammingError

from tally_recon.audit import verify_chain
from tally_recon.errors import (
    DatabaseUnavailableError,
    ErrorCode,
    LLMTimeout,
    PersistenceFailedError,
    RunNotFoundError,
)
from tally_recon.persistence.db import connect_with_retry, create_engine, db_errors, sqlite_path
from tally_recon.persistence.models import DecimalString, UtcDateTime
from tally_recon.persistence.store import Store
from tally_recon.schemas.common import LLMUsage, RecommendedAction
from tally_recon.schemas.matching import InvoiceFingerprint
from tally_recon.schemas.review import ApprovalDecision, FinalOutcome, ReviewerChoice
from tally_recon.schemas.run import RunEventType, RunStatus

KEY = "b" * 64


async def new_run(store: Store, key: str = KEY) -> UUID:
    run_id = uuid4()
    await store.create_run(run_id, key)
    return run_id


async def audit(store: Store, run_id: UUID, n: int = 3) -> None:
    for i in range(n):
        await store.append_audit(
            run_id, actor="agent:test", node="n", action="completed",
            input_value={"i": i, "amount": Decimal("1.10")}, output_summary=f"step {i}",
            usage=LLMUsage(calls=1, input_tokens=10, output_tokens=5) if i else None,
            error_code=ErrorCode.LLM_TIMEOUT if i == 2 else None, model="m",
        )  # fmt: skip


async def test_audit_records_form_a_verifiable_chain(store: Store) -> None:
    run_id = await new_run(store)
    await audit(store, run_id)
    records = await store.list_audit(run_id)
    assert [r.seq for r in records] == [1, 2, 3]
    assert records[0].prev_hash is None and records[1].prev_hash == records[0].record_hash
    assert records[1].usage == LLMUsage(calls=1, input_tokens=10, output_tokens=5)
    assert records[2].error_code is ErrorCode.LLM_TIMEOUT
    assert verify_chain(records) is None


@pytest.mark.parametrize(
    "statement",
    ["UPDATE audit_records SET output_summary = 'forged'", "DELETE FROM audit_records"],
)
async def test_database_rejects_audit_updates_and_deletes(store: Store, statement: str) -> None:
    run_id = await new_run(store)
    await audit(store, run_id, 1)
    with pytest.raises(IntegrityError, match="append-only"):
        async with store._sessions.begin() as s:
            await s.execute(text(statement))
    assert len(await store.list_audit(run_id)) == 1


async def test_postgres_also_rejects_truncate(store: Store, db_url: str) -> None:
    """TRUNCATE skips row triggers in PostgreSQL; migration 0001 blocks it separately."""
    if not db_url.startswith("postgresql"):
        pytest.skip("TRUNCATE exists only on PostgreSQL (run with TEST_DATABASE_URL)")
    run_id = await new_run(store)
    await audit(store, run_id, 1)
    with pytest.raises(IntegrityError, match="append-only"):
        async with store._sessions.begin() as s:
            await s.execute(text("TRUNCATE audit_records"))
    assert len(await store.list_audit(run_id)) == 1


async def test_only_one_active_run_per_idempotency_key(store: Store) -> None:
    first = await new_run(store)
    assert await store.find_active_run(KEY) == (first, RunStatus.RUNNING)
    with pytest.raises(IntegrityError):
        await new_run(store)
    for inactive in (RunStatus.FAILED, RunStatus.CANCELLED, RunStatus.INTERRUPTED):
        await store.set_run_status(first, inactive)
        assert await store.find_active_run(KEY) is None
    second = await new_run(store)  # a finished-badly run frees the key
    assert await store.find_active_run(KEY) == (second, RunStatus.RUNNING)


async def test_run_status_and_lookup_errors(store: Store) -> None:
    run_id = await new_run(store)
    await store.set_run_status(run_id, RunStatus.COMPLETED, "done " * 200)
    assert await store.get_run_status(run_id) is RunStatus.COMPLETED
    assert await store.idempotency_key_of(run_id) == KEY
    assert await store.runs_with_status(RunStatus.COMPLETED) == [run_id]
    missing = uuid4()
    for call in (store.get_run_status(missing), store.idempotency_key_of(missing),
                 store.set_run_status(missing, RunStatus.FAILED)):  # fmt: skip
        with pytest.raises(RunNotFoundError):
            await call


async def test_events_are_sequenced_and_replayable(store: Store) -> None:
    run_id = await new_run(store)
    err = LLMTimeout("x").to_info()
    for i in range(3):
        await store.append_event(run_id, RunEventType.NODE_COMPLETED, f"m{i}", node="n",
                                 data={"i": i}, error=err if i == 1 else None)  # fmt: skip
    events = await store.list_events(run_id)
    assert [e.seq for e in events] == [1, 2, 3]
    assert events[1].error == err and events[2].data == {"i": 2}
    assert [e.seq for e in await store.list_events(run_id, after_seq=2)] == [3]


async def test_decisions_are_upserted(store: Store) -> None:
    run_id = await new_run(store)
    base = ApprovalDecision(discrepancy_id="d_" + "1" * 16, choice=ReviewerChoice.REJECT,
                            reviewer="anon", decided_at=datetime(2026, 12, 18, tzinfo=UTC),
                            outcome=FinalOutcome.DISMISSED)  # fmt: skip
    await store.save_decision(run_id, base)
    changed = base.model_copy(update={
        "choice": ReviewerChoice.OVERRIDE, "override_action": RecommendedAction.HOLD,
        "comment": "Vendor called", "outcome": FinalOutcome.HELD,
    })  # fmt: skip
    await store.save_decision(run_id, changed)
    assert await store.list_decisions(run_id) == [changed]


async def test_invoice_history_round_trips_exact_decimals(store: Store) -> None:
    run_a, run_b = await new_run(store), await new_run(store, "c" * 64)
    fp = InvoiceFingerprint(
        vendor_key="kaveri",
        invoice_number="INV-1",
        currency="INR",
        invoice_date=date(2026, 12, 1),
        total=Decimal("1234567.8900"),
    )
    await store.record_invoice(run_a, fp)
    await store.record_invoice(run_a, fp)  # idempotent
    assert await store.invoice_history() == [fp]
    assert await store.invoice_history(exclude_run=run_a) == []
    assert await store.invoice_history(exclude_run=run_b) == [fp]


async def test_document_metadata_only(store: Store, db_url: str) -> None:
    from tally_recon.agents.intake import Upload, intake_document
    from tally_recon.documents.base import DocumentLimits
    from tally_recon.schemas.common import DocumentType
    from tests.pdf_factory import make_pdf

    run_id = await new_run(store)
    doc = intake_document(
        Upload(doc_type=DocumentType.INVOICE, filename="inv.pdf", data=make_pdf(["Invoice INV-1"])),
        DocumentLimits(max_bytes=1_000_000, max_pages=5, max_chars=50_000),
    )
    await store.save_documents(run_id, [doc])
    await store.save_documents(run_id, [doc])  # replace, not duplicate
    async with store._sessions() as s:
        rows = (await s.execute(text("SELECT * FROM documents"))).mappings().all()
    assert len(rows) == 1 and rows[0]["sha256"] == doc.sha256
    assert "Invoice INV-1" not in str(dict(rows[0]))


async def test_driver_errors_are_translated_without_leaking_sql() -> None:
    with pytest.raises(DatabaseUnavailableError) as unavailable:
        async with db_errors():
            raise OperationalError("SELECT secret FROM t", {}, Exception("db down"))
    assert "secret" not in str(unavailable.value)
    with pytest.raises(PersistenceFailedError):
        async with db_errors():
            raise ProgrammingError("SELECT 1", {}, Exception("syntax"))
    with pytest.raises(IntegrityError):  # left to callers (idempotency races)
        async with db_errors():
            raise IntegrityError("INSERT", {}, Exception("dup"))


async def test_connect_with_retry_gives_up_with_typed_error() -> None:
    engine = create_engine("postgresql+psycopg://u:p@127.0.0.1:1/none?connect_timeout=1")
    try:
        with pytest.raises(DatabaseUnavailableError, match="after 2 attempts"):
            await connect_with_retry(engine, retries=2, backoff_s=0)
    finally:
        await engine.dispose()


async def test_connect_with_retry_succeeds(db_url: str) -> None:
    engine = create_engine(db_url)
    await connect_with_retry(engine, retries=1, backoff_s=0)
    await engine.dispose()


def test_column_types_enforce_utc_and_exact_decimals() -> None:
    dt, dec = UtcDateTime(), DecimalString()
    with pytest.raises(ValueError, match="naive"):
        dt.process_bind_param(datetime(2026, 1, 1), None)  # type: ignore[arg-type]  # noqa: DTZ001
    naive = dt.process_result_value(datetime(2026, 1, 1), None)  # type: ignore[arg-type]  # noqa: DTZ001
    assert naive is not None and naive.tzinfo is UTC
    assert dt.process_bind_param(None, None) is None  # type: ignore[arg-type]
    assert dec.process_bind_param(Decimal("1E+2"), None) == "100"  # type: ignore[arg-type]
    assert dec.process_result_value(None, None) is None  # type: ignore[arg-type]


def test_sqlite_path_requires_a_database() -> None:
    assert sqlite_path("sqlite+aiosqlite:///./var/x.db") == "./var/x.db"
    with pytest.raises(ValueError, match="no database path"):
        sqlite_path("sqlite+aiosqlite://")
