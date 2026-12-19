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
}
"""Discrepancy types a vendor email may mention."""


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
    """Items the vendor must hear about: a follow-up outcome on a vendor-actionable type."""
    by_id = {d.discrepancy_id: d for d in decisions}
    return tuple(
        (item, by_id[item.discrepancy.id])
        for item in items
        if item.discrepancy.id in by_id
        and by_id[item.discrepancy.id].outcome in VENDOR_FOLLOW_UP_OUTCOMES
        and item.discrepancy.type in VENDOR_ACTIONABLE
    )
