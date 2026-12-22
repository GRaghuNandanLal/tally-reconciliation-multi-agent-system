"""Response bodies built from run state: what the browser needs, nothing more.

Left out on purpose: extracted document text, analyses that failed verification (the
reviewer sees raw facts instead; the audit trail keeps the record) and internal ids.
"""

from __future__ import annotations

from uuid import UUID

from pydantic import Field

from tally_recon.audit import verify_chain
from tally_recon.errors import ErrorInfo
from tally_recon.schemas.api import SampleSet
from tally_recon.schemas.common import DocumentType, FrozenModel, LLMUsage
from tally_recon.schemas.documents import ExtractionOutcome, IntakeDocument, IntakeStatus, OcrInfo
from tally_recon.schemas.matching import MatchResult
from tally_recon.schemas.review import ApprovalDecision, ReviewItem
from tally_recon.schemas.run import AuditRecord, EmailDraft, NodeError, RunState, RunStatus


class DocumentView(FrozenModel):
    doc_type: DocumentType
    filename: str
    size_bytes: int
    page_count: int
    status: IntakeStatus
    error: ErrorInfo | None
    redacted: dict[str, int] = Field(default_factory=dict)
    """Counts per kind (bank account, IBAN, card). Values are never stored."""
    injection_rules: tuple[str, ...] = ()
    ocr: OcrInfo | None = None
    """Set when the text was read from a photo or scan."""


class RunView(FrozenModel):
    run_id: UUID
    status: RunStatus
    sample_id: str | None
    summary: str | None
    documents: tuple[DocumentView, ...]
    extractions: tuple[ExtractionOutcome, ...]
    match: MatchResult | None
    review_items: tuple[ReviewItem, ...]
    decisions: tuple[ApprovalDecision, ...]
    email_draft: EmailDraft | None
    usage: LLMUsage
    errors: tuple[NodeError, ...]
    events_url: str
    audit_url: str


class RunStatusView(FrozenModel):
    run_id: UUID
    status: RunStatus


class AuditView(FrozenModel):
    run_id: UUID
    chain_intact: bool
    first_broken_seq: int | None
    records: tuple[AuditRecord, ...]


class SampleView(SampleSet):
    responses_recorded_with: str | None
    """Model the cached responses came from; ``offline-oracle`` means no real model."""


class ConfigView(FrozenModel):
    demo_mode: bool
    live_llm: bool
    max_upload_bytes: int
    max_pages: int
    max_ocr_pages: int
    rate_limit_runs_per_minute: int


def document_view(doc: IntakeDocument) -> DocumentView:
    return DocumentView(
        doc_type=doc.doc_type,
        filename=doc.filename,
        size_bytes=doc.size_bytes,
        page_count=doc.page_count,
        status=doc.status,
        error=doc.error,
        redacted={r.kind.value: r.count for r in doc.redactions},
        injection_rules=tuple(sorted({f.rule_id for f in doc.injection_findings})),
        ocr=doc.ocr,
    )


def run_view(
    run_id: UUID,
    status: RunStatus,
    state: RunState | None,
    decisions: list[ApprovalDecision],
) -> RunView:
    """``state`` is None in the instant between creating a run and its first checkpoint."""
    base = f"/api/runs/{run_id}"
    order = list(DocumentType)
    if state is None:
        state = RunState(run_id=run_id, idempotency_key="0" * 64)
    return RunView(
        run_id=run_id,
        status=status,
        sample_id=state.sample_id,
        summary=state.summary,
        documents=tuple(document_view(state.documents[t]) for t in order if t in state.documents),
        extractions=tuple(state.extractions[t] for t in order if t in state.extractions),
        match=state.match,
        review_items=state.review_items,
        decisions=tuple(decisions),
        email_draft=state.email_draft,
        usage=state.usage,
        errors=state.errors,
        events_url=f"{base}/events",
        audit_url=f"{base}/audit",
    )


def audit_view(run_id: UUID, records: list[AuditRecord]) -> AuditView:
    broken = verify_chain(records)
    return AuditView(
        run_id=run_id,
        chain_intact=broken is None,
        first_broken_seq=broken,
        records=tuple(records),
    )
