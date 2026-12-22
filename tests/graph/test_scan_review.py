"""A photo or scan never passes without a person confirming what was read."""

from __future__ import annotations

from typing import Any
from uuid import UUID

import pytest

from tally_recon.errors import InputValidationError
from tally_recon.persistence.store import Store
from tally_recon.schemas.common import RecommendedAction
from tally_recon.schemas.matching import DiscrepancyType
from tally_recon.schemas.review import DecisionInput, FinalOutcome, ReviewerChoice
from tally_recon.schemas.run import RunStatus
from tally_recon.service import RunService
from tests.fakes import FactfulLLM, schemas_requested
from tests.image_factory import needs_tesseract, photo_of
from tests.support import CLEAN, PRICE, demo, open_service, run_to_pause

pytestmark = needs_tesseract
SCAN = DiscrepancyType.READ_FROM_IMAGE


async def decide(svc: RunService, run_id: UUID, kind: DiscrepancyType, **choice: Any) -> None:
    for item in (await svc.get_state(run_id)).review_items:
        if item.discrepancy.type is kind:
            decision = DecisionInput(discrepancy_id=item.discrepancy.id, **choice)
            await svc.record_decision(run_id, decision, reviewer="anon-7f3a")


async def history_size(store: Store) -> int:
    return len(await store.invoice_history())


async def test_clean_scan_waits_for_a_person_then_completes(db_url: str) -> None:
    llm = FactfulLLM(truth=demo(CLEAN).truth)
    async with open_service(db_url, llm) as (svc, store):
        run_id, status = await run_to_pause(svc, CLEAN, invoice=photo_of(CLEAN, "invoice"))
        assert status is RunStatus.AWAITING_APPROVAL  # the same PDFs complete on their own
        state = await svc.get_state(run_id)
        assert [i.discrepancy.type for i in state.review_items] == [SCAN]
        assert "LLMExceptionAnalysis" not in schemas_requested(llm)  # no model call for the check
        assert sum("READ FROM AN IMAGE" in r.system for r in llm.requests) == 1

        with pytest.raises(InputValidationError):  # cannot be waved away
            await decide(svc, run_id, SCAN, choice=ReviewerChoice.REJECT)
        assert await history_size(store) == 0
        await decide(svc, run_id, SCAN, choice=ReviewerChoice.APPROVE)
        assert await svc.finalize(run_id) is RunStatus.COMPLETED
        summary = (await svc.get_state(run_id)).summary
        assert await history_size(store) == 1
    assert summary is not None and "confirmed the values" in summary


async def test_unconfirmed_scan_reaches_neither_vendor_nor_history(db_url: str) -> None:
    """The "price variance" may only be a misread digit."""
    llm = FactfulLLM(truth=demo(PRICE).truth, action=RecommendedAction.REQUEST_CREDIT_NOTE)
    async with open_service(db_url, llm) as (svc, store):
        run_id, _ = await run_to_pause(svc, PRICE, invoice=photo_of(PRICE, "invoice"))
        await decide(svc, run_id, DiscrepancyType.PRICE_VARIANCE, choice=ReviewerChoice.APPROVE)
        await decide(
            svc, run_id, SCAN, choice=ReviewerChoice.OVERRIDE,
            override_action=RecommendedAction.HOLD, comment="unit price is 8.55 on paper",
        )  # fmt: skip
        assert await svc.finalize(run_id) is RunStatus.COMPLETED
        state = await svc.get_state(run_id)
        assert await history_size(store) == 0
    assert state.email_draft is None
    assert {d.outcome for d in state.decisions} == {
        FinalOutcome.CREDIT_NOTE_REQUESTED,
        FinalOutcome.HELD,
    }


async def test_confirmed_scan_still_drafts_the_vendor_email(db_url: str) -> None:
    llm = FactfulLLM(truth=demo(PRICE).truth, action=RecommendedAction.REQUEST_CREDIT_NOTE)
    async with open_service(db_url, llm) as (svc, _store):
        run_id, _ = await run_to_pause(svc, PRICE, invoice=photo_of(PRICE, "invoice"))
        await decide(svc, run_id, DiscrepancyType.PRICE_VARIANCE, choice=ReviewerChoice.APPROVE)
        await decide(svc, run_id, SCAN, choice=ReviewerChoice.APPROVE)
        await svc.finalize(run_id)
        draft = (await svc.get_state(run_id)).email_draft
    assert draft is not None and "image" not in draft.body
