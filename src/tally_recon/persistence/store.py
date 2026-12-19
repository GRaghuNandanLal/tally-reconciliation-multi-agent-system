"""All database access for runs, documents, decisions, events, history and the audit trail.

One class, one session per operation, typed domain objects in and out. The audit trail is
append-only: this class exposes no way to update or delete audit records, and the
database rejects such statements too.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from tally_recon.audit import record_hash, sha256_hex
from tally_recon.errors import ErrorCode, ErrorInfo, RunNotFoundError
from tally_recon.llm.budget import LLMCallRecord
from tally_recon.persistence.db import db_errors, idempotent
from tally_recon.persistence.models import (
    AuditRow,
    DecisionRow,
    DocumentRow,
    EventRow,
    InvoiceFingerprintRow,
    LLMCallRow,
    RunRow,
)
from tally_recon.schemas.common import LLMUsage, RecommendedAction
from tally_recon.schemas.documents import IntakeDocument
from tally_recon.schemas.matching import InvoiceFingerprint
from tally_recon.schemas.review import ApprovalDecision, FinalOutcome, ReviewerChoice
from tally_recon.schemas.run import (
    AuditRecord,
    RunEvent,
    RunEventType,
    RunStatus,
)

INACTIVE_STATUSES = (RunStatus.FAILED, RunStatus.CANCELLED, RunStatus.INTERRUPTED)
"""A run in one of these states no longer claims its idempotency key: resubmitting the
same documents starts a fresh run. Mirrors the partial unique index in the migration."""


def utcnow() -> datetime:
    return datetime.now(UTC)


class Store:
    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        *,
        retry_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        on_event: Callable[[UUID], None] | None = None,
    ) -> None:
        self._sessions = sessions
        self.retry_sleep = retry_sleep
        self._on_event = on_event
        """Called after an event commits (wakes the run's live streams)."""
        # Serialises sequence allocation per run (single process, decision D8). The
        # (run_id, seq) unique constraints still guard against any other writer.
        self._locks: defaultdict[UUID, asyncio.Lock] = defaultdict(asyncio.Lock)

    # -- runs -------------------------------------------------------------------------
    async def create_run(self, run_id: UUID, idempotency_key: str) -> None:
        now = utcnow()
        async with db_errors(), self._sessions.begin() as s:
            s.add(
                RunRow(
                    id=run_id,
                    idempotency_key=idempotency_key,
                    status=RunStatus.RUNNING.value,
                    created_at=now,
                    updated_at=now,
                )
            )

    @idempotent
    async def find_active_run(self, idempotency_key: str) -> tuple[UUID, RunStatus] | None:
        async with db_errors(), self._sessions() as s:
            row = await s.scalar(
                select(RunRow).where(
                    RunRow.idempotency_key == idempotency_key,
                    RunRow.status.not_in([status.value for status in INACTIVE_STATUSES]),
                )
            )
        return None if row is None else (row.id, RunStatus(row.status))

    @idempotent
    async def get_run_status(self, run_id: UUID) -> RunStatus:
        async with db_errors(), self._sessions() as s:
            status = await s.scalar(select(RunRow.status).where(RunRow.id == run_id))
        if status is None:
            raise RunNotFoundError(str(run_id))
        return RunStatus(status)

    @idempotent
    async def idempotency_key_of(self, run_id: UUID) -> str:
        async with db_errors(), self._sessions() as s:
            key = await s.scalar(select(RunRow.idempotency_key).where(RunRow.id == run_id))
        if key is None:
            raise RunNotFoundError(str(run_id))
        return key

    @idempotent
    async def set_run_status(
        self, run_id: UUID, status: RunStatus, summary: str | None = None
    ) -> None:
        async with db_errors(), self._sessions.begin() as s:
            row = await s.get(RunRow, run_id)
            if row is None:
                raise RunNotFoundError(str(run_id))
            row.status = status.value
            row.updated_at = utcnow()
            if summary is not None:
                row.summary = summary[:500]

    @idempotent
    async def runs_with_status(self, status: RunStatus) -> list[UUID]:
        async with db_errors(), self._sessions() as s:
            return list(await s.scalars(select(RunRow.id).where(RunRow.status == status.value)))

    # -- documents ----------------------------------------------------------------------
    @idempotent
    async def save_documents(self, run_id: UUID, documents: Sequence[IntakeDocument]) -> None:
        """Metadata only. Raw bytes are never persisted; sanitized text lives in run state."""
        async with db_errors(), self._sessions.begin() as s:
            await s.execute(delete(DocumentRow).where(DocumentRow.run_id == run_id))
            for doc in documents:
                s.add(
                    DocumentRow(
                        run_id=run_id,
                        doc_type=doc.doc_type.value,
                        filename=doc.filename,
                        sha256=doc.sha256,
                        size_bytes=doc.size_bytes,
                        page_count=doc.page_count,
                        status=doc.status.value,
                        error_code=doc.error.code.value if doc.error else None,
                        redaction_count=sum(r.count for r in doc.redactions),
                        injection_finding_count=len(doc.injection_findings),
                    )
                )

    # -- decisions ----------------------------------------------------------------------
    @idempotent
    async def save_decision(self, run_id: UUID, decision: ApprovalDecision) -> None:
        async with db_errors(), self._sessions.begin() as s:
            row = await s.get(DecisionRow, (run_id, decision.discrepancy_id))
            if row is None:
                row = DecisionRow(run_id=run_id, discrepancy_id=decision.discrepancy_id)
                s.add(row)
            row.choice = decision.choice.value
            row.override_action = (
                decision.override_action.value if decision.override_action else None
            )
            row.comment = decision.comment
            row.reviewer = decision.reviewer
            row.decided_at = decision.decided_at
            row.outcome = decision.outcome.value

    @idempotent
    async def list_decisions(self, run_id: UUID) -> list[ApprovalDecision]:
        async with db_errors(), self._sessions() as s:
            rows = await s.scalars(
                select(DecisionRow)
                .where(DecisionRow.run_id == run_id)
                .order_by(DecisionRow.discrepancy_id)
            )
            return [
                ApprovalDecision(
                    discrepancy_id=r.discrepancy_id,
                    choice=ReviewerChoice(r.choice),
                    override_action=RecommendedAction(r.override_action)
                    if r.override_action
                    else None,
                    comment=r.comment,
                    reviewer=r.reviewer,
                    decided_at=r.decided_at,
                    outcome=FinalOutcome(r.outcome),
                )
                for r in rows
            ]

    # -- duplicate-detection history -------------------------------------------------------
    @idempotent
    async def record_invoice(self, run_id: UUID, fingerprint: InvoiceFingerprint) -> None:
        async with db_errors(), self._sessions.begin() as s:
            await s.merge(
                InvoiceFingerprintRow(
                    run_id=run_id,
                    vendor_key=fingerprint.vendor_key,
                    invoice_number=fingerprint.invoice_number,
                    invoice_date=fingerprint.invoice_date,
                    total=fingerprint.total,
                    currency=fingerprint.currency,
                    recorded_at=utcnow(),
                )
            )

    @idempotent
    async def invoice_history(self, *, exclude_run: UUID | None = None) -> list[InvoiceFingerprint]:
        async with db_errors(), self._sessions() as s:
            query = select(InvoiceFingerprintRow).order_by(InvoiceFingerprintRow.recorded_at)
            if exclude_run is not None:
                query = query.where(InvoiceFingerprintRow.run_id != exclude_run)
            rows = await s.scalars(query)
            return [
                InvoiceFingerprint(
                    vendor_key=r.vendor_key,
                    invoice_number=r.invoice_number,
                    invoice_date=r.invoice_date,
                    total=r.total,
                    currency=r.currency,
                )
                for r in rows
            ]

    # -- events -------------------------------------------------------------------------
    async def append_event(
        self,
        run_id: UUID,
        type_: RunEventType,
        message: str,
        *,
        node: str | None = None,
        data: dict[str, str | int | bool | None] | None = None,
        error: ErrorInfo | None = None,
    ) -> RunEvent:
        async with self._locks[run_id], db_errors(), self._sessions.begin() as s:
            last = await s.scalar(select(func.max(EventRow.seq)).where(EventRow.run_id == run_id))
            event = RunEvent(
                seq=(last or 0) + 1,
                run_id=run_id,
                type=type_,
                at=utcnow(),
                node=node,
                message=message[:300],
                data=data or {},
                error=error,
            )
            s.add(
                EventRow(
                    run_id=run_id,
                    seq=event.seq,
                    type=event.type.value,
                    at=event.at,
                    node=event.node,
                    message=event.message,
                    data=dict(event.data),
                    error=event.error.model_dump(mode="json") if event.error else None,
                )
            )
        if self._on_event is not None:
            self._on_event(run_id)
        return event

    @idempotent
    async def list_events(self, run_id: UUID, *, after_seq: int = 0) -> list[RunEvent]:
        async with db_errors(), self._sessions() as s:
            rows = await s.scalars(
                select(EventRow)
                .where(EventRow.run_id == run_id, EventRow.seq > after_seq)
                .order_by(EventRow.seq)
            )
            return [
                RunEvent(
                    seq=r.seq,
                    run_id=r.run_id,
                    type=RunEventType(r.type),
                    at=r.at,
                    node=r.node,
                    message=r.message,
                    data=r.data,
                    error=ErrorInfo.model_validate(r.error) if r.error else None,
                )
                for r in rows
            ]

    # -- audit trail (append-only) ---------------------------------------------------------
    async def append_audit(
        self,
        run_id: UUID,
        *,
        actor: str,
        node: str,
        action: str,
        input_value: Any,
        output_summary: str,
        decision: str | None = None,
        error_code: ErrorCode | None = None,
        model: str | None = None,
        usage: LLMUsage | None = None,
    ) -> AuditRecord:
        """Append one hash-chained record. ``input_value`` is hashed, never stored."""
        async with self._locks[run_id], db_errors(), self._sessions.begin() as s:
            last = await s.scalar(
                select(AuditRow)
                .where(AuditRow.run_id == run_id)
                .order_by(AuditRow.seq.desc())
                .limit(1)
            )
            unsigned = AuditRecord(
                id=uuid4(),
                run_id=run_id,
                seq=(last.seq if last else 0) + 1,
                occurred_at=utcnow(),
                actor=actor,
                node=node,
                action=action,
                input_hash=sha256_hex(input_value),
                output_summary=output_summary[:500],
                decision=decision,
                error_code=error_code,
                model=model[:64] if model else None,
                usage=usage,
                prev_hash=last.record_hash if last else None,
                record_hash="0" * 64,
            )
            record = unsigned.model_copy(update={"record_hash": record_hash(unsigned)})
            s.add(
                AuditRow(
                    id=record.id,
                    run_id=record.run_id,
                    seq=record.seq,
                    occurred_at=record.occurred_at,
                    actor=record.actor,
                    node=record.node,
                    action=record.action,
                    input_hash=record.input_hash,
                    output_summary=record.output_summary,
                    decision=record.decision,
                    error_code=record.error_code.value if record.error_code else None,
                    model=record.model,
                    usage=record.usage.model_dump(mode="json") if record.usage else None,
                    prev_hash=record.prev_hash,
                    record_hash=record.record_hash,
                )
            )
        return record

    @idempotent
    async def list_audit(self, run_id: UUID) -> list[AuditRecord]:
        async with db_errors(), self._sessions() as s:
            rows = await s.scalars(
                select(AuditRow).where(AuditRow.run_id == run_id).order_by(AuditRow.seq)
            )
            return [
                AuditRecord(
                    id=r.id,
                    run_id=r.run_id,
                    seq=r.seq,
                    occurred_at=r.occurred_at,
                    actor=r.actor,
                    node=r.node,
                    action=r.action,
                    input_hash=r.input_hash,
                    output_summary=r.output_summary,
                    decision=r.decision,
                    error_code=ErrorCode(r.error_code) if r.error_code else None,
                    model=r.model,
                    usage=LLMUsage.model_validate(r.usage) if r.usage else None,
                    prev_hash=r.prev_hash,
                    record_hash=r.record_hash,
                )
                for r in rows
            ]

    # -- LLM call ledger (implements llm.budget.SpendLedger) --------------------------------
    async def record_llm_call(self, call: LLMCallRecord) -> None:
        async with db_errors(), self._sessions.begin() as s:
            s.add(
                LLMCallRow(
                    run_id=call.run_id,
                    node=call.node,
                    model=call.model[:100],
                    outcome=call.outcome,
                    attempt=call.attempt,
                    input_tokens=call.input_tokens,
                    output_tokens=call.output_tokens,
                    cost_usd=call.cost_usd,
                    latency_ms=call.latency_ms,
                    at=call.at,
                )
            )

    @idempotent
    async def spend_since(self, since: datetime) -> Decimal:
        """Sum in Python: costs are exact decimal strings (no float SUM in the database)."""
        async with db_errors(), self._sessions() as s:
            costs = await s.scalars(select(LLMCallRow.cost_usd).where(LLMCallRow.at >= since))
            return sum(costs, Decimal(0))

    @idempotent
    async def list_llm_calls(self, run_id: UUID) -> list[LLMCallRecord]:
        async with db_errors(), self._sessions() as s:
            rows = await s.scalars(
                select(LLMCallRow).where(LLMCallRow.run_id == run_id).order_by(LLMCallRow.id)
            )
            return [
                LLMCallRecord(
                    run_id=r.run_id,
                    node=r.node,
                    model=r.model,
                    outcome=r.outcome,
                    attempt=r.attempt,
                    input_tokens=r.input_tokens,
                    output_tokens=r.output_tokens,
                    cost_usd=r.cost_usd,
                    latency_ms=r.latency_ms,
                    at=r.at,
                )
                for r in rows
            ]
