"""Approval rules: review cards, decision resolution, completeness, vendor follow-ups."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from tally_recon.agents.approval import (
    build_review_items,
    follow_up_items,
    require_complete,
    resolve_decision,
)
from tally_recon.errors import ErrorCode, InputValidationError, LLMTimeout, RunStateConflictError
from tally_recon.schemas.common import RecommendedAction, Severity
from tally_recon.schemas.matching import Discrepancy, DiscrepancyType
from tally_recon.schemas.review import (
    DecisionInput,
    ExceptionAnalysis,
    FinalOutcome,
    ReviewerChoice,
    ReviewItem,
    ReviewItemStatus,
    VerificationIssue,
    VerificationIssueKind,
    VerificationResult,
)
from tests.builders import finding

NOW = datetime(2026, 12, 18, tzinfo=UTC)
A = RecommendedAction


def analysis(d: Discrepancy, action: A = A.HOLD) -> ExceptionAnalysis:
    return ExceptionAnalysis(
        discrepancy_id=d.id, explanation=d.summary, severity=Severity.MEDIUM,
        recommended_action=action, cited_facts=(), attempt=1,
    )  # fmt: skip


def verified(d: Discrepancy, passed: bool = True, attempt: int = 1) -> VerificationResult:
    issues = (
        ()
        if passed
        else (VerificationIssue(kind=VerificationIssueKind.UNCITED_NUMBER, detail="1"),)
    )
    return VerificationResult(discrepancy_id=d.id, attempt=attempt, passed=passed, issues=issues)  # type: ignore[arg-type]


def card(d: Discrepancy, action: A | None = A.HOLD) -> ReviewItem:
    if action is None:
        return ReviewItem(
            discrepancy=d,
            status=ReviewItemStatus.NEEDS_HUMAN_REVIEW,
            analysis=None,
            failure_reason="x",
        )
    return ReviewItem(discrepancy=d, status=ReviewItemStatus.VERIFIED, analysis=analysis(d, action))


def decide(item: ReviewItem, choice: ReviewerChoice, **kw: object) -> object:
    return resolve_decision(
        item, DecisionInput(discrepancy_id=item.discrepancy.id, choice=choice, **kw),  # type: ignore[arg-type]
        reviewer="anon-1", decided_at=NOW,
    )  # fmt: skip


def test_only_verified_analyses_reach_the_reviewer() -> None:
    ok, bad, failed, missing = (
        finding("price"),
        finding("short"),
        *(finding("price").model_copy(update={"id": f"d_{c * 16}"}) for c in "ab"),
    )
    items = build_review_items(
        [ok, bad, failed, missing],
        {ok.id: analysis(ok), bad.id: analysis(bad)},
        {ok.id: verified(ok), bad.id: verified(bad, passed=False, attempt=2)},
        {failed.id: LLMTimeout("slow").to_info()},
    )
    assert [i.status for i in items] == [
        ReviewItemStatus.VERIFIED,
        *[ReviewItemStatus.NEEDS_HUMAN_REVIEW] * 3,
    ]
    assert items[0].analysis == analysis(ok)
    assert all(i.analysis is None for i in items[1:])
    assert "failed fact verification 2 time(s)" in (items[1].failure_reason or "")
    assert ErrorCode.LLM_TIMEOUT.value in (items[2].failure_reason or "")
    assert items[3].failure_reason == "No AI analysis was produced."


@pytest.mark.parametrize(
    ("action", "outcome"),
    [
        (A.APPROVE, FinalOutcome.APPROVED),
        (A.HOLD, FinalOutcome.HELD),
        (A.REJECT, FinalOutcome.REJECTED),
        (A.REQUEST_CREDIT_NOTE, FinalOutcome.CREDIT_NOTE_REQUESTED),
    ],
)
def test_approve_accepts_the_recommendation(action: A, outcome: FinalOutcome) -> None:
    decision = decide(card(finding(), action), ReviewerChoice.APPROVE)
    assert decision.outcome is outcome  # type: ignore[attr-defined]


def test_reject_dismisses_as_false_positive() -> None:
    assert decide(card(finding()), ReviewerChoice.REJECT).outcome is FinalOutcome.DISMISSED  # type: ignore[attr-defined]
    assert decide(card(finding(), None), ReviewerChoice.REJECT).outcome is FinalOutcome.DISMISSED  # type: ignore[attr-defined]


def test_override_sets_the_final_action_and_keeps_the_comment() -> None:
    d = decide(card(finding(), None), ReviewerChoice.OVERRIDE,
               override_action=A.REQUEST_CREDIT_NOTE, comment="Agreed with buyer")  # fmt: skip
    assert d.outcome is FinalOutcome.CREDIT_NOTE_REQUESTED  # type: ignore[attr-defined]
    assert d.comment == "Agreed with buyer" and d.reviewer == "anon-1"  # type: ignore[attr-defined]


def test_approve_is_impossible_without_a_verified_recommendation() -> None:
    with pytest.raises(InputValidationError) as exc:
        decide(card(finding(), None), ReviewerChoice.APPROVE)
    assert "choice" in exc.value.field_errors


def test_decision_for_another_item_is_a_caller_bug() -> None:
    item = card(finding("price"))
    with pytest.raises(ValueError, match="does not belong"):
        resolve_decision(
            item, DecisionInput(discrepancy_id=finding("short").id, choice=ReviewerChoice.REJECT),
            reviewer="r", decided_at=NOW,
        )  # fmt: skip


def test_require_complete_orders_by_card_and_rejects_gaps() -> None:
    items = [card(finding("price")), card(finding("short"))]
    d1, d2 = (decide(i, ReviewerChoice.REJECT) for i in items)
    assert require_complete(items, [d2, d1]) == (d1, d2)  # type: ignore[list-item]
    with pytest.raises(RunStateConflictError) as exc:
        require_complete(items, [d1])  # type: ignore[list-item]
    assert "1 item(s) still need a decision" in exc.value.to_info().message
    with pytest.raises(RunStateConflictError):
        require_complete(items[:1], [d1, d2])  # type: ignore[list-item]
    with pytest.raises(RunStateConflictError):
        require_complete(items, [d1, d1, d2])  # type: ignore[list-item]


def test_vendor_follow_ups_exclude_internal_and_closed_items() -> None:
    price, short = finding("price"), finding("short")
    injection = price.model_copy(
        update={"id": "d_" + "c" * 16, "type": DiscrepancyType.SUSPECTED_PROMPT_INJECTION}
    )
    items = [card(price, A.APPROVE), card(short), card(injection)]
    decisions = [decide(items[0], ReviewerChoice.APPROVE), decide(items[1], ReviewerChoice.APPROVE),
                 decide(items[2], ReviewerChoice.APPROVE)]  # fmt: skip
    assert [i.discrepancy.id for i, _ in follow_up_items(items, decisions)] == [short.id]  # type: ignore[arg-type]
    rejected = [decisions[0], decide(items[1], ReviewerChoice.REJECT), decisions[2]]
    assert follow_up_items(items, rejected) == ()  # type: ignore[arg-type]
