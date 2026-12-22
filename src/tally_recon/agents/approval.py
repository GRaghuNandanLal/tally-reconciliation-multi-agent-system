"""Human Approval Gate logic (deterministic): building review cards and resolving the
reviewer's decisions into final outcomes. The LangGraph interrupt lives in the graph;
this module holds the rules so the service layer and the graph apply the same ones.

Button semantics (decision D3):
* **Approve**  accept the agent's recommendation as the final action. Only possible when
  there is a verified recommendation.
* **Reject**   dismiss the exception as a false positive: no action is taken.
* **Override** choose a different final action; a comment is mandatory.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime

from tally_recon.errors import ErrorInfo, InputValidationError, RunStateConflictError
from tally_recon.schemas.common import RecommendedAction, Severity
from tally_recon.schemas.matching import Discrepancy, DiscrepancyType
from tally_recon.schemas.review import (
    ACTION_TO_OUTCOME,
    VENDOR_FOLLOW_UP_OUTCOMES,
    ApprovalDecision,
    DecisionInput,
    ExceptionAnalysis,
    FinalOutcome,
    ReviewerChoice,
    ReviewItem,
    ReviewItemStatus,
    VerificationResult,
)

VENDOR_ACTIONABLE = frozenset(DiscrepancyType) - {
    DiscrepancyType.SUSPECTED_PROMPT_INJECTION,  # internal security matter
    DiscrepancyType.PROCESSING_FAILED,  # our processing problem, not the vendor's
    DiscrepancyType.READ_FROM_IMAGE,  # our reading of the document, not the vendor's error
}
"""Discrepancy types a vendor email may mention."""


def scan_check(d: Discrepancy) -> ReviewItem:
    """The card that makes a person check a photo or scan. No model is asked: the text is
    fixed, and approving it means "the values match the original"."""
    return ReviewItem(
        discrepancy=d,
        status=ReviewItemStatus.VERIFIED,
        analysis=ExceptionAnalysis(
            discrepancy_id=d.id,
            explanation="Compare every value read from this document with the original. "
            "Confirm only if they all match. If any value is wrong, say which one and put "
            "the invoice on hold or reject it.",
            severity=Severity.MEDIUM,
            recommended_action=RecommendedAction.APPROVE,
            cited_facts=(),
            attempt=1,
        ),
    )


def scans_confirmed(items: Sequence[ReviewItem], decisions: Sequence[ApprovalDecision]) -> bool:
    """False if a reviewer did not confirm the values read from some image. Those values
    must then not reach a vendor email or the duplicate-invoice history."""
    scans = {
        i.discrepancy.id for i in items if i.discrepancy.type is DiscrepancyType.READ_FROM_IMAGE
    }
    return all(d.outcome is FinalOutcome.APPROVED for d in decisions if d.discrepancy_id in scans)


def build_review_items(
    discrepancies: Sequence[Discrepancy],
    analyses: Mapping[str, ExceptionAnalysis],
    verifications: Mapping[str, VerificationResult],
    failures: Mapping[str, ErrorInfo],
) -> tuple[ReviewItem, ...]:
    """One card per discrepancy. Only an analysis that passed verification is shown;
    anything else (LLM failure, failed twice) becomes ``needs_human_review`` with the
    matcher's facts and deterministic summary only."""
    items = []
    for d in discrepancies:
        if d.type is DiscrepancyType.READ_FROM_IMAGE:
            items.append(scan_check(d))
            continue
        analysis, verification = analyses.get(d.id), verifications.get(d.id)
        if analysis is not None and verification is not None and verification.passed:
            items.append(
                ReviewItem(discrepancy=d, status=ReviewItemStatus.VERIFIED, analysis=analysis)
            )
            continue
        if d.id in failures:
            reason = f"The AI analysis was unavailable ({failures[d.id].code.value})."
        elif verification is not None:
            reason = (
                f"The AI analysis failed fact verification {verification.attempt} time(s) "
                "and is not shown."
            )
        else:
            reason = "No AI analysis was produced."
        items.append(
            ReviewItem(
                discrepancy=d,
                status=ReviewItemStatus.NEEDS_HUMAN_REVIEW,
                analysis=None,
                failure_reason=reason,
            )
        )
    return tuple(items)


def resolve_decision(
    item: ReviewItem, decision: DecisionInput, *, reviewer: str, decided_at: datetime
) -> ApprovalDecision:
    """Validate one decision against its review card and resolve its final outcome."""
    if decision.discrepancy_id != item.discrepancy.id:
        raise ValueError("decision does not belong to this item")  # caller bug
    if decision.choice is ReviewerChoice.APPROVE:
        if item.analysis is None:
            raise InputValidationError(
                f"approve without recommendation: {item.discrepancy.id}",
                field_errors={
                    "choice": "This item has no verified recommendation to approve. "
                    "Choose Override with an action, or Reject."
                },
                message="This item has no recommendation to approve.",
            )
        outcome = ACTION_TO_OUTCOME[item.analysis.recommended_action]
    elif decision.choice is ReviewerChoice.REJECT:
        if item.discrepancy.type is DiscrepancyType.READ_FROM_IMAGE:
            raise InputValidationError(
                f"scan check dismissed: {item.discrepancy.id}",
                field_errors={
                    "choice": "Confirm the values against the original, or choose Override."
                },
                message="A document read from an image cannot be dismissed unchecked.",
            )
        outcome = FinalOutcome.DISMISSED
    else:
        if decision.override_action is None:  # pragma: no cover - DecisionInput guarantees
            raise ValueError("override without action")
        outcome = ACTION_TO_OUTCOME[decision.override_action]
    return ApprovalDecision(
        **decision.model_dump(), reviewer=reviewer, decided_at=decided_at, outcome=outcome
    )


def require_complete(
    items: Sequence[ReviewItem], decisions: Sequence[ApprovalDecision]
) -> tuple[ApprovalDecision, ...]:
    """Decisions in review-card order; raises unless every card has exactly one."""
    by_id = {d.discrepancy_id: d for d in decisions}
    unknown = set(by_id) - {i.discrepancy.id for i in items}
    if unknown or len(by_id) != len(decisions):
        raise RunStateConflictError(f"unknown or repeated decisions: {sorted(unknown)}")
    missing = [i.discrepancy.id for i in items if i.discrepancy.id not in by_id]
    if missing:
        raise RunStateConflictError(
            f"missing decisions: {missing}",
            message=f"{len(missing)} item(s) still need a decision.",
        )
    return tuple(by_id[i.discrepancy.id] for i in items)


def follow_up_items(
    items: Sequence[ReviewItem], decisions: Sequence[ApprovalDecision]
) -> tuple[tuple[ReviewItem, ApprovalDecision], ...]:
    """Items the vendor must hear about: a follow-up outcome on a vendor-actionable type.
    None if a scan was not confirmed: the finding may only be a misread digit."""
    if not scans_confirmed(items, decisions):
        return ()
    by_id = {d.discrepancy_id: d for d in decisions}
    return tuple(
        (item, by_id[item.discrepancy.id])
        for item in items
        if item.discrepancy.id in by_id
        and by_id[item.discrepancy.id].outcome in VENDOR_FOLLOW_UP_OUTCOMES
        and item.discrepancy.type in VENDOR_ACTIONABLE
    )
