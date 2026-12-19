"""Run-level schemas: graph state, audit records, SSE events, vendor email draft, usage."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, PositiveInt

from tally_recon.errors import ErrorCode, ErrorInfo
from tally_recon.schemas.common import (
    DocumentType,
    FrozenModel,
    LLMUsage,
    Sha256Hex,
    UtcDatetime,
)
from tally_recon.schemas.documents import ExtractionOutcome, IntakeDocument
from tally_recon.schemas.matching import DiscrepancyId, MatchResult
from tally_recon.schemas.review import (
    ApprovalDecision,
    ExceptionAnalysis,
    ReviewItem,
    VerificationResult,
)


class RunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    """Nothing useful could be produced (e.g. every document rejected, run timeout before match)."""
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"
    """Process stopped mid-run (deploy/shutdown). Resumable from the last checkpoint."""


TERMINAL_STATUSES = frozenset({RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED})


class ErrorScope(StrEnum):
    RUN = "run"
    DOCUMENT = "document"
    LINE = "line"
    DISCREPANCY = "discrepancy"


class NodeError(FrozenModel):
    """A recorded, non-fatal failure. The run continues; the item is degraded."""

    node: Annotated[str, Field(max_length=64)]
    scope: ErrorScope
    ref: Annotated[str, Field(max_length=120)] | None
    """Document type, line ref or discrepancy id the error is scoped to."""
    error: ErrorInfo


class EmailDraft(FrozenModel):
    """Vendor follow-up. There is deliberately no 'sent' state anywhere in the system."""

    status: Literal["draft"] = "draft"
    vendor_name: Annotated[str, Field(max_length=500)] | None
    subject: Annotated[str, Field(max_length=150)]
    body: Annotated[str, Field(max_length=4000)]
    discrepancy_ids: tuple[DiscrepancyId, ...]
    generated_by: Literal["llm", "template"]
    """``template`` when the LLM was unavailable or its draft failed verification: the
    deterministic template is built from matcher facts only, so it always verifies."""
    fallback_reason: Annotated[str, Field(max_length=300)] | None = None


def append_errors(left: Sequence[NodeError], right: Sequence[NodeError]) -> tuple[NodeError, ...]:
    """Reducer for ``RunState.errors``: append-only, order-preserving.

    Accepts lists as well as tuples because checkpoints deserialize tuples as lists.
    """
    return (*left, *right)


class RunState(FrozenModel):
    """LangGraph state. Nodes return partial updates; ``errors`` is append-only."""

    run_id: UUID
    idempotency_key: Sha256Hex
    """sha256(pipeline_version + sorted document hashes). Unique in the DB."""
    status: RunStatus = RunStatus.PENDING
    sample_id: Annotated[str, Field(pattern=r"^[a-z0-9_\-]{1,64}$")] | None = None
    """Set for curated demo runs: they match against the sample's own invoice history
    and are never added to the shared history (so one visitor's sample run cannot turn
    the next visitor's into a "duplicate")."""

    documents: dict[DocumentType, IntakeDocument] = Field(default_factory=dict)
    extractions: dict[DocumentType, ExtractionOutcome] = Field(default_factory=dict)
    match: MatchResult | None = None
    analysis_round: Annotated[int, Field(ge=0, le=2)] = 0
    """Analyst passes completed: 1 = first drafts, 2 = the single revision pass."""
    analyses: dict[DiscrepancyId, ExceptionAnalysis] = Field(default_factory=dict)
    """Latest analysis per discrepancy (attempt 2 replaces attempt 1)."""
    verifications: dict[DiscrepancyId, VerificationResult] = Field(default_factory=dict)
    """Latest verification per discrepancy."""
    review_items: tuple[ReviewItem, ...] = ()
    decisions: tuple[ApprovalDecision, ...] = ()
    email_draft: EmailDraft | None = None
    summary: Annotated[str, Field(max_length=500)] | None = None

    usage: LLMUsage = LLMUsage()
    errors: Annotated[tuple[NodeError, ...], append_errors] = ()


class AuditRecord(FrozenModel):
    """Append-only, hash-chained record written by every node and every human decision."""

    id: UUID
    run_id: UUID
    seq: PositiveInt
    """Monotonic per run. (run_id, seq) is unique."""
    occurred_at: UtcDatetime
    actor: Annotated[str, Field(pattern=r"^(agent|user|system):[A-Za-z0-9_.\-]{1,64}$")]
    node: Annotated[str, Field(max_length=64)]
    action: Annotated[str, Field(max_length=64)]
    input_hash: Sha256Hex
    """sha256 of the canonical JSON of the node's input (never the input itself)."""
    output_summary: Annotated[str, Field(max_length=500)]
    decision: Annotated[str, Field(max_length=64)] | None = None
    error_code: ErrorCode | None = None
    model: Annotated[str, Field(max_length=64)] | None = None
    usage: LLMUsage | None = None
    prev_hash: Sha256Hex | None
    """record_hash of seq-1 (None for seq 1). Makes tampering detectable."""
    record_hash: Sha256Hex


class RunEventType(StrEnum):
    RUN_STARTED = "run_started"
    NODE_STARTED = "node_started"
    NODE_COMPLETED = "node_completed"
    NODE_DEGRADED = "node_degraded"
    """Node finished but recorded one or more NodeErrors."""
    AWAITING_APPROVAL = "awaiting_approval"
    DECISION_RECORDED = "decision_recorded"
    RUN_COMPLETED = "run_completed"
    RUN_FAILED = "run_failed"
    RUN_CANCELLED = "run_cancelled"
    HEARTBEAT = "heartbeat"


JsonScalar = str | int | bool | None


class RunEvent(FrozenModel):
    """One SSE message. Persisted, so a reconnecting client replays from Last-Event-ID."""

    seq: PositiveInt
    run_id: UUID
    type: RunEventType
    at: UtcDatetime
    node: Annotated[str, Field(max_length=64)] | None = None
    message: Annotated[str, Field(max_length=300)]
    """Human-readable, client-safe one-liner for the timeline."""
    data: dict[str, JsonScalar] = Field(default_factory=dict)
    error: ErrorInfo | None = None
