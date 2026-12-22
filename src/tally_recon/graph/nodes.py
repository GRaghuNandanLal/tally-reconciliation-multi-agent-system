"""Graph node bodies. Each takes the current ``RunState`` and returns a :class:`Step`:
the partial state update plus what the audit trail should record about it.

Nodes hold no LangGraph-specific code (except the approval gate's ``interrupt``), which
keeps them unit-testable; ``graph.build`` wraps them with auditing, events and error
handling.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langgraph.types import interrupt

from tally_recon.agents.analyst import analyze_many
from tally_recon.agents.approval import (
    build_review_items,
    follow_up_items,
    require_complete,
    resolve_decision,
    scans_confirmed,
)
from tally_recon.agents.communication import draft_email, email_nonce_seed
from tally_recon.agents.extraction import extract_all
from tally_recon.agents.intake import Upload, intake_all
from tally_recon.agents.matching import match_documents
from tally_recon.agents.verifier import verify_analysis
from tally_recon.documents.base import DocumentLimits
from tally_recon.errors import ErrorInfo, InternalError, RunStateConflictError
from tally_recon.llm.base import StructuredLLM
from tally_recon.normalization import vendor_key
from tally_recon.observability import LogTracer, Tracer
from tally_recon.persistence.store import Store
from tally_recon.pipeline import build_match_input
from tally_recon.samples import SampleLibrary
from tally_recon.schemas.common import DocumentType, LLMUsage
from tally_recon.schemas.documents import IntakeStatus, Invoice
from tally_recon.schemas.matching import DiscrepancyType, InvoiceFingerprint, MatchTolerances
from tally_recon.schemas.review import ApprovalDecision, DecisionInput, VerificationResult
from tally_recon.schemas.run import ErrorScope, NodeError, RunState, RunStatus


@dataclass(frozen=True)
class RunContext:
    """Per-invocation data that must NOT be checkpointed (raw upload bytes)."""

    uploads: tuple[Upload, ...] = ()


@dataclass(frozen=True)
class Deps:
    llm: StructuredLLM
    store: Store
    limits: DocumentLimits
    tolerances: MatchTolerances
    tracer: Tracer = field(default_factory=LogTracer)
    samples: SampleLibrary | None = None


@dataclass(frozen=True)
class Step:
    update: dict[str, Any]
    summary: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    model: str | None = None
    decision: str | None = None
    errors: tuple[NodeError, ...] = ()


def _model(llm: StructuredLLM) -> str | None:
    name = getattr(llm, "model_name", None)
    return name if isinstance(name, str) else None


def invoice_of(state: RunState) -> Invoice | None:
    outcome = state.extractions.get(DocumentType.INVOICE)
    return outcome.document if outcome and isinstance(outcome.document, Invoice) else None


# --------------------------------------------------------------------------------------- #
async def intake(state: RunState, deps: Deps, uploads: Sequence[Upload]) -> Step:
    if not uploads:
        # Raw bytes live only in memory; a run cut off before intake cannot be resumed.
        raise RunStateConflictError("intake reached without uploads")
    documents = await intake_all(list(uploads), deps.limits)
    await deps.store.save_documents(state.run_id, list(documents.values()))
    errors = tuple(
        NodeError(node="intake", scope=ErrorScope.DOCUMENT, ref=t.value, error=d.error)
        for t, d in documents.items()
        if d.error is not None
    )
    accepted = sum(d.status is IntakeStatus.ACCEPTED for d in documents.values())
    redactions = sum(r.count for d in documents.values() for r in d.redactions)
    findings = sum(len(d.injection_findings) for d in documents.values())
    return Step(
        update={"documents": documents, "status": RunStatus.RUNNING},
        summary=(
            f"{accepted}/{len(documents)} documents accepted; {redactions} redaction(s); "
            f"{findings} suspected instruction(s) neutralised"
        ),
        errors=errors,
    )


async def extraction(state: RunState, deps: Deps) -> Step:
    outcomes = await extract_all(state.documents, deps.llm)
    usage = sum((o.usage for o in outcomes.values()), LLMUsage())
    errors = tuple(
        NodeError(node="extraction", scope=ErrorScope.DOCUMENT, ref=t.value, error=o.error)
        for t, o in outcomes.items()
        if o.error is not None
    )
    ok = sum(o.document is not None for o in outcomes.values())
    return Step(
        update={"extractions": outcomes, "usage": state.usage + usage},
        summary=f"{ok}/{len(outcomes)} documents extracted",
        usage=usage,
        model=_model(deps.llm),
        errors=errors,
    )


async def matching(state: RunState, deps: Deps) -> Step:
    if state.sample_id is not None:
        if deps.samples is None:
            raise InternalError("sample run without a sample library")
        history = deps.samples.history(state.sample_id)
    else:
        history = tuple(await deps.store.invoice_history(exclude_run=state.run_id))
    result = match_documents(
        build_match_input(state.documents, state.extractions, deps.tolerances, history)
    )
    counts = Counter(d.type.value for d in result.discrepancies)
    detail = ", ".join(f"{t} x{n}" for t, n in sorted(counts.items())) or "none"
    return Step(
        update={"match": result},
        summary=f"{result.status.value}: {len(result.discrepancies)} discrepancies ({detail})",
        decision=result.status.value,
    )


async def analyze(state: RunState, deps: Deps) -> Step:
    """Round 1 analyses every discrepancy; round 2 retries only failed verifications."""
    if state.match is None:
        raise RunStateConflictError("analyze reached without a match result")
    round_ = state.analysis_round + 1
    targets: list[tuple[Any, VerificationResult | None]]
    if round_ == 1:
        targets = [
            (d, None)
            for d in state.match.discrepancies
            if d.type is not DiscrepancyType.READ_FROM_IMAGE  # a fixed check, not a judgement
        ]
    else:
        targets = [
            (d, v)
            for d in state.match.discrepancies
            if (v := state.verifications.get(d.id)) is not None and not v.passed
        ]
    outcomes = await analyze_many(targets, deps.llm, attempt=round_)
    analyses = dict(state.analyses)
    errors = []
    for o in outcomes:
        if o.analysis is not None:
            analyses[o.discrepancy.id] = o.analysis
        elif o.error is not None:
            errors.append(
                NodeError(
                    node="analyst",
                    scope=ErrorScope.DISCREPANCY,
                    ref=o.discrepancy.id,
                    error=o.error,
                )
            )
    usage = sum((o.usage for o in outcomes), LLMUsage())
    produced = sum(o.analysis is not None for o in outcomes)
    return Step(
        update={"analyses": analyses, "analysis_round": round_, "usage": state.usage + usage},
        summary=f"round {round_}: {produced}/{len(outcomes)} analyses produced",
        usage=usage,
        model=_model(deps.llm),
        errors=tuple(errors),
    )


async def verify(state: RunState, deps: Deps) -> Step:
    if state.match is None:
        raise RunStateConflictError("verify reached without a match result")
    verifications = dict(state.verifications)
    checked = passed = 0
    for d in state.match.discrepancies:
        analysis = state.analyses.get(d.id)
        if analysis is not None and analysis.attempt == state.analysis_round:
            result = verify_analysis(analysis, d)
            verifications[d.id] = result
            checked += 1
            passed += result.passed
    return Step(
        update={"verifications": verifications},
        summary=f"round {state.analysis_round}: {passed}/{checked} analyses passed verification",
    )


def needs_revision(state: RunState) -> bool:
    return state.analysis_round == 1 and any(not v.passed for v in state.verifications.values())


def _analysis_failures(state: RunState) -> dict[str, ErrorInfo]:
    return {
        e.ref: e.error
        for e in state.errors
        if e.node == "analyst" and e.scope is ErrorScope.DISCREPANCY and e.ref
    }


async def prepare_review(state: RunState, deps: Deps) -> Step:
    if state.match is None:
        raise RunStateConflictError("review reached without a match result")
    items = build_review_items(
        state.match.discrepancies, state.analyses, state.verifications, _analysis_failures(state)
    )
    flagged = sum(i.analysis is None for i in items)
    # The stored status and the awaiting_approval event are published by the run service
    # once the graph has paused, i.e. after this update is checkpointed (see
    # RunService._publish_reached_status).
    return Step(
        update={"review_items": items, "status": RunStatus.AWAITING_APPROVAL},
        summary=f"{len(items)} item(s) awaiting approval; {flagged} need full human review",
    )


def validate_decisions(
    state: RunState, raw: Sequence[Mapping[str, Any]]
) -> tuple[ApprovalDecision, ...]:
    """Re-check resumed decisions against the review cards (the service already did; the
    graph does not trust its input)."""
    decisions = [ApprovalDecision.model_validate(d) for d in raw]
    ordered = require_complete(state.review_items, decisions)
    items = {i.discrepancy.id: i for i in state.review_items}
    fields = set(DecisionInput.model_fields)
    return tuple(
        resolve_decision(
            items[d.discrepancy_id],
            DecisionInput.model_validate(d.model_dump(include=fields)),
            reviewer=d.reviewer,
            decided_at=d.decided_at,
        )
        for d in ordered
    )


async def approval_gate(state: RunState, deps: Deps) -> Step:
    """Pause for the human. On resume LangGraph re-runs this node from the top with
    ``interrupt`` returning the decisions, so nothing before it may have side effects."""
    raw = interrupt({"run_id": str(state.run_id), "items": len(state.review_items)})
    if not isinstance(raw, list):
        raise RunStateConflictError("approval resumed without a decision list")
    decisions = validate_decisions(state, raw)
    counts = Counter(d.outcome.value for d in decisions)
    summary = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
    return Step(
        update={"decisions": decisions, "status": RunStatus.RUNNING},
        summary=f"{len(decisions)} decision(s) applied ({summary})",
        decision=summary[:64],
    )


def follow_ups(state: RunState) -> bool:
    return bool(follow_up_items(state.review_items, state.decisions))


async def communicate(state: RunState, deps: Deps) -> Step:
    items = follow_up_items(state.review_items, state.decisions)
    seed = email_nonce_seed(items)
    outcome = await draft_email(items, invoice_of(state), deps.llm, nonce_seed=seed)
    errors: tuple[NodeError, ...] = ()
    if outcome.error is not None:
        errors = (
            NodeError(node="communication", scope=ErrorScope.RUN, ref="email", error=outcome.error),
        )
    return Step(
        update={"email_draft": outcome.draft, "usage": state.usage + outcome.usage},
        summary=(
            f"vendor email drafted ({outcome.draft.generated_by}) covering "
            f"{len(outcome.draft.discrepancy_ids)} item(s); not sent"
        ),
        usage=outcome.usage,
        model=outcome.model,
        decision=outcome.draft.generated_by,
        errors=errors,
    )


def run_summary(state: RunState) -> str:
    if state.match is None or not state.match.discrepancies:
        return "Clean three-way match: no exceptions."
    if all(d.type is DiscrepancyType.READ_FROM_IMAGE for d in state.match.discrepancies):
        if scans_confirmed(state.review_items, state.decisions):
            return "Clean three-way match. A reviewer confirmed the values read from images."
        return "No mismatches found, but a reviewer did not confirm the values read from images."
    counts = Counter(d.outcome.value for d in state.decisions)
    parts = ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in sorted(counts.items()))
    email = " Vendor email drafted." if state.email_draft else ""
    return f"{len(state.match.discrepancies)} exception(s) reviewed: {parts}.{email}"


def fingerprint(invoice: Invoice | None) -> InvoiceFingerprint | None:
    if invoice is None or not invoice.vendor_name or not vendor_key(invoice.vendor_name):
        return None
    return InvoiceFingerprint(
        vendor_key=vendor_key(invoice.vendor_name),
        invoice_number=invoice.invoice_number,
        invoice_date=invoice.invoice_date,
        total=invoice.total,
        currency=invoice.currency,
    )


async def finalize(state: RunState, deps: Deps) -> Step:
    summary = run_summary(state)
    fp = fingerprint(invoice_of(state))
    confirmed = scans_confirmed(state.review_items, state.decisions)
    if fp is not None and state.sample_id is None and confirmed:
        await deps.store.record_invoice(state.run_id, fp)
    return Step(  # status + run_completed: published by the service after the checkpoint
        update={"status": RunStatus.COMPLETED, "summary": summary},
        summary=summary,
    )
