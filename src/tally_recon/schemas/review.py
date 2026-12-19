"""Exception analysis, verification, and the human approval gate."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, ValidationInfo, field_validator, model_validator

from tally_recon.schemas.common import FrozenModel, RecommendedAction, Severity, UtcDatetime
from tally_recon.schemas.matching import Discrepancy, DiscrepancyId


class CitedFact(FrozenModel):
    key: Annotated[str, Field(max_length=120)]
    value: Annotated[str, Field(max_length=120)]


class ExceptionAnalysis(FrozenModel):
    """Analyst output after binding to a discrepancy (the LLM never supplies the id)."""

    discrepancy_id: DiscrepancyId
    explanation: Annotated[str, Field(min_length=1, max_length=1200)]
    severity: Severity
    recommended_action: RecommendedAction
    cited_facts: tuple[CitedFact, ...]
    attempt: Literal[1, 2]
    """1 = first draft, 2 = the single revision allowed after failed verification."""


class VerificationIssueKind(StrEnum):
    UNKNOWN_FACT_KEY = "unknown_fact_key"  # cited a key the matcher didn't produce
    FACT_VALUE_MISMATCH = "fact_value_mismatch"  # cited the right key with the wrong value
    UNCITED_NUMBER = "uncited_number"  # prose contains a number not in the facts
    ACTION_NOT_ALLOWED = "action_not_allowed"  # violates DISCREPANCY_POLICY
    SEVERITY_BELOW_FLOOR = "severity_below_floor"  # violates DISCREPANCY_POLICY


class VerificationIssue(FrozenModel):
    kind: VerificationIssueKind
    detail: Annotated[str, Field(max_length=300)]


class VerificationResult(FrozenModel):
    discrepancy_id: DiscrepancyId
    attempt: Literal[1, 2]
    passed: bool
    issues: tuple[VerificationIssue, ...] = ()

    @model_validator(mode="after")
    def _passed_iff_no_issues(self) -> Self:
        if self.passed == bool(self.issues):
            raise ValueError("passed must be True exactly when there are no issues")
        return self


class ReviewItemStatus(StrEnum):
    VERIFIED = "verified"
    """Analyst explanation passed verification; shown with its recommendation."""
    NEEDS_HUMAN_REVIEW = "needs_human_review"
    """Analysis failed verification twice or the LLM failed; only raw facts are shown."""


class ReviewItem(FrozenModel):
    """One card in the approval UI."""

    discrepancy: Discrepancy
    status: ReviewItemStatus
    analysis: ExceptionAnalysis | None
    failure_reason: Annotated[str, Field(max_length=300)] | None = None

    @model_validator(mode="after")
    def _analysis_matches_status(self) -> Self:
        if self.status is ReviewItemStatus.VERIFIED and self.analysis is None:
            raise ValueError("a VERIFIED item must carry its analysis")
        if self.status is ReviewItemStatus.NEEDS_HUMAN_REVIEW and self.analysis is not None:
            raise ValueError("a NEEDS_HUMAN_REVIEW item shows raw facts only, not an analysis")
        if self.analysis is not None and self.analysis.discrepancy_id != self.discrepancy.id:
            raise ValueError("analysis is bound to a different discrepancy")
        return self


# --------------------------------------------------------------------------- #
# Human approval gate
# --------------------------------------------------------------------------- #
class ReviewerChoice(StrEnum):
    APPROVE = "approve"
    """Accept the agent's recommended action as the final action."""
    REJECT = "reject"
    """Dismiss the exception: the reviewer judges it a false positive; no action taken."""
    OVERRIDE = "override"
    """Choose a different final action. A comment is mandatory."""


Comment = Annotated[str, StringConstraints(strip_whitespace=True, max_length=1000)]


class DecisionChoice(FrozenModel):
    """The reviewer's choice for one item (the API body; the item id is in the URL)."""

    choice: ReviewerChoice
    # validate_default: the rules below must also run when a field is left out, so the
    # error names the field the reviewer has to fix.
    override_action: RecommendedAction | None = Field(default=None, validate_default=True)
    comment: Comment | None = Field(default=None, validate_default=True)

    @field_validator("override_action")
    @classmethod
    def _action_only_with_override(
        cls, value: RecommendedAction | None, info: ValidationInfo
    ) -> RecommendedAction | None:
        choice = info.data.get("choice")
        if choice is ReviewerChoice.OVERRIDE and value is None:
            raise ValueError("override_action is required when choice is 'override'")
        if choice is not None and choice is not ReviewerChoice.OVERRIDE and value is not None:
            raise ValueError("override_action is only allowed when choice is 'override'")
        return value

    @field_validator("comment")
    @classmethod
    def _comment_required_for_override(cls, value: str | None, info: ValidationInfo) -> str | None:
        if info.data.get("choice") is ReviewerChoice.OVERRIDE and not value:
            raise ValueError("a comment is required when choice is 'override'")
        return value


class DecisionInput(DecisionChoice):
    """A choice bound to the review item it is for."""

    discrepancy_id: DiscrepancyId


class FinalOutcome(StrEnum):
    APPROVED = "approved"
    HELD = "held"
    REJECTED = "rejected"
    CREDIT_NOTE_REQUESTED = "credit_note_requested"
    DISMISSED = "dismissed"


ACTION_TO_OUTCOME: dict[RecommendedAction, FinalOutcome] = {
    RecommendedAction.APPROVE: FinalOutcome.APPROVED,
    RecommendedAction.HOLD: FinalOutcome.HELD,
    RecommendedAction.REJECT: FinalOutcome.REJECTED,
    RecommendedAction.REQUEST_CREDIT_NOTE: FinalOutcome.CREDIT_NOTE_REQUESTED,
}

VENDOR_FOLLOW_UP_OUTCOMES: frozenset[FinalOutcome] = frozenset(
    {FinalOutcome.HELD, FinalOutcome.REJECTED, FinalOutcome.CREDIT_NOTE_REQUESTED}
)
"""Outcomes that make the Communication Agent draft a vendor email."""


class ApprovalDecision(DecisionInput):
    """A recorded decision: the submitted input plus who, when, and the resolved outcome."""

    reviewer: Annotated[str, Field(min_length=1, max_length=120)]
    decided_at: UtcDatetime
    outcome: FinalOutcome
