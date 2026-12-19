"""Communication Agent: draft-only, verified LLM drafts, deterministic template fallback."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from datagen.offline import facts_payload
from tally_recon.agents import communication
from tally_recon.agents.communication import draft_email, header_facts, item_facts, template_draft
from tally_recon.agents.verifier import uncited_numbers
from tally_recon.errors import ErrorCode, LLMUnavailable
from tally_recon.schemas.common import RecommendedAction, Severity
from tally_recon.schemas.review import (
    ACTION_TO_OUTCOME,
    ApprovalDecision,
    ExceptionAnalysis,
    ReviewerChoice,
    ReviewItem,
    ReviewItemStatus,
)
from tests.builders import VENDOR, finding, invoice
from tests.fakes import FactfulLLM

NOW = datetime(2026, 12, 18, tzinfo=UTC)
INVOICE = invoice(("SKU-1", "10", "105.00"))


def follow_up(kind: str, action: RecommendedAction) -> tuple[ReviewItem, ApprovalDecision]:
    d = finding(kind)
    analysis = ExceptionAnalysis(discrepancy_id=d.id, explanation=d.summary, severity=Severity.HIGH,
                                 recommended_action=action, cited_facts=(), attempt=1)  # fmt: skip
    item = ReviewItem(discrepancy=d, status=ReviewItemStatus.VERIFIED, analysis=analysis)
    decision = ApprovalDecision(
        discrepancy_id=d.id, choice=ReviewerChoice.APPROVE, reviewer="anon-1",
        decided_at=NOW, outcome=ACTION_TO_OUTCOME[action],
    )  # fmt: skip
    return item, decision


ITEMS = [follow_up("price", RecommendedAction.REQUEST_CREDIT_NOTE),
         follow_up("short", RecommendedAction.HOLD)]  # fmt: skip


async def test_verified_llm_draft_is_used() -> None:
    llm = FactfulLLM()
    outcome = await draft_email(ITEMS, INVOICE, llm, nonce_seed="run-1")
    draft = outcome.draft
    assert draft.generated_by == "llm" and draft.status == "draft"
    assert draft.vendor_name == VENDOR and "INV-1001" in draft.subject
    assert draft.discrepancy_ids == tuple(i.discrepancy.id for i, _ in ITEMS)
    assert outcome.error is None and outcome.usage.calls == 1 and outcome.model == "factful"


async def test_prompt_carries_namespaced_facts_and_actions_only() -> None:
    llm = FactfulLLM()
    await draft_email(ITEMS, INVOICE, llm, nonce_seed="run-1")
    payload = facts_payload(llm.requests[0])
    assert [i["action"] for i in payload["items"]] == ["request_credit_note", "hold"]
    assert all(k.startswith("item1.") for k in payload["items"][0]["facts"])
    assert payload["invoice"]["invoice.invoice_number"] == "INV-1001"
    assert "comment" not in llm.requests[0].user.lower().replace("internal comments", "")


async def test_draft_quoting_an_unverified_number_falls_back_to_template() -> None:
    outcome = await draft_email(ITEMS, INVOICE, FactfulLLM(bad_email=True), nonce_seed="r")
    assert outcome.draft.generated_by == "template"
    assert "could not be verified" in (outcome.draft.fallback_reason or "")
    assert "12345.67" not in outcome.draft.body
    assert outcome.error is None and outcome.usage.calls == 1


async def test_llm_failure_falls_back_to_template_with_typed_error() -> None:
    llm = FactfulLLM(email_error=LLMUnavailable("down"))
    outcome = await draft_email(ITEMS, INVOICE, llm, nonce_seed="r")
    assert outcome.draft.generated_by == "template"
    assert outcome.error is not None and outcome.error.code is ErrorCode.LLM_UNAVAILABLE


def test_template_quotes_only_facts_and_requests_the_decided_action() -> None:
    draft = template_draft(ITEMS, INVOICE, reason=None)
    facts = [*header_facts(INVOICE).values(), *item_facts(ITEMS).values()]
    assert uncited_numbers(draft.body, facts) == []
    assert "Please issue a credit note" in draft.body
    assert "holding payment" in draft.body
    assert draft.body.startswith(f"Dear {VENDOR},")
    assert draft.body.rstrip().endswith("Accounts Payable")


def test_template_without_invoice_details_still_reads_well() -> None:
    draft = template_draft(ITEMS[:1], None, reason="x")
    assert draft.body.startswith("Dear Supplier,") and "your invoice" in draft.body
    assert draft.vendor_name is None


def test_template_stays_within_the_body_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(communication, "BODY_MAX", 700)
    draft = template_draft(ITEMS * 10, INVOICE, reason=None)
    assert len(draft.body) <= 700
    assert "more item(s); details to follow." in draft.body


async def test_nothing_to_email_is_a_caller_bug() -> None:
    with pytest.raises(ValueError, match="no follow-up"):
        await draft_email([], INVOICE, FactfulLLM(), nonce_seed="r")


def test_no_code_path_can_send() -> None:
    text = Path(communication.__file__).read_text(encoding="utf-8").lower()
    for forbidden in ("smtplib", "sendmail", "send_message", "requests.post", "httpx"):
        assert forbidden not in text
