"""An offline stand-in for the model, used to record demo caches without an API key.

Extraction comes from the echo oracle (the ground truth, formatted as printed). Analyses
and vendor emails are written from the facts block in the prompt only: they restate the
matcher's summary and cite its facts, which always passes verification. They show the
pipeline working; they are NOT examples of model quality, and caches recorded this way
say ``recorded_with: offline-oracle``. Re-record with ``--live`` once a key is set.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel

from datagen.echo import echo_llm
from tally_recon.llm.base import LLMRequest, LLMResponse
from tally_recon.schemas.common import LLMUsage, RecommendedAction, Severity
from tally_recon.schemas.ground_truth import GroundTruthSet
from tally_recon.schemas.llm import (
    LLMCitedFact,
    LLMEmailDraft,
    LLMExceptionAnalysis,
    LLMGoodsReceipt,
    LLMInvoice,
    LLMPurchaseOrder,
)

OFFLINE_MODEL = "offline-oracle"
EXTRACTION_SCHEMAS = (LLMPurchaseOrder, LLMInvoice, LLMGoodsReceipt)
_FACTS = re.compile(r"<facts-[0-9a-f]{16}>\n(.*)\n</facts-[0-9a-f]{16}>", re.DOTALL)
_ALLOWED = re.compile(r"exactly one of: ([a-z_, ]+)\.")
_FLOOR = re.compile(r'at least "([a-z]+)"')


def facts_payload(request: LLMRequest[Any]) -> dict[str, Any]:
    match = _FACTS.search(request.user)
    if match is None:
        raise ValueError("prompt has no fenced facts block")
    payload: dict[str, Any] = json.loads(match.group(1))
    return payload


def allowed_actions(request: LLMRequest[Any]) -> list[RecommendedAction]:
    match = _ALLOWED.search(request.system)
    if match is None:
        raise ValueError("system prompt lists no allowed actions")
    return [RecommendedAction(a.strip()) for a in match.group(1).split(",")]


def _conservative(allowed: list[RecommendedAction]) -> RecommendedAction:
    """A stand-in reviewer pays nothing it has doubts about: hold whenever allowed."""
    return RecommendedAction.HOLD if RecommendedAction.HOLD in allowed else allowed[0]


def fact_based_analysis(
    request: LLMRequest[Any], *, action: RecommendedAction | None = None, extra: str = ""
) -> LLMExceptionAnalysis:
    payload = facts_payload(request)
    facts: dict[str, str] = payload["facts"]
    floor = _FLOOR.search(request.system)
    if floor is None:
        raise ValueError("system prompt states no severity floor")
    allowed = allowed_actions(request)
    return LLMExceptionAnalysis(
        explanation=f"{payload['summary']} Please review before payment.{extra}",
        severity=Severity(floor.group(1)),
        recommended_action=action if action in allowed else _conservative(allowed),
        cited_facts=[LLMCitedFact(key=k, value=v) for k, v in list(facts.items())[:3]],
    )


def fact_based_email(request: LLMRequest[Any], *, extra: str = "") -> LLMEmailDraft:
    payload = facts_payload(request)
    invoice: dict[str, str] = payload["invoice"]
    number = invoice.get("invoice.invoice_number", "your invoice")
    lines = [f"- {item['problem']}" for item in payload["items"]]
    body = (
        f"Dear {payload['supplier'] or 'Supplier'},\n\nRegarding invoice {number}:\n"
        + "\n".join(lines)
        + f"\n\nRegards,\nAccounts Payable{extra}"
    )
    cited = [LLMCitedFact(key=k, value=v) for k, v in invoice.items()][:2]
    return LLMEmailDraft(subject=f"Invoice {number}: queries", body=body, cited_facts=cited)


class OfflineDemoLLM:
    model_name = OFFLINE_MODEL

    def __init__(self, truth: GroundTruthSet) -> None:
        self._extractor = echo_llm(truth)

    async def complete[T: BaseModel](self, request: LLMRequest[T]) -> LLMResponse[T]:
        if request.schema in EXTRACTION_SCHEMAS:
            extracted = await self._extractor.complete(request)
            return LLMResponse(parsed=extracted.parsed, model=OFFLINE_MODEL, usage=LLMUsage())
        parsed: BaseModel
        if request.schema is LLMExceptionAnalysis:
            parsed = fact_based_analysis(request)
        elif request.schema is LLMEmailDraft:
            parsed = fact_based_email(request)
        else:
            raise ValueError(f"unexpected schema {request.schema.__name__}")
        if not isinstance(parsed, request.schema):
            raise TypeError("schema mismatch")
        return LLMResponse(parsed=parsed, model=OFFLINE_MODEL, usage=LLMUsage())
