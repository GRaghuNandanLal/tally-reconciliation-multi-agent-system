"""Wire schemas: the exact shapes the LLM must return (OpenAI structured outputs).

Design rules for every model in this module:

* Compatible with strict structured outputs: every field required, ``None`` expressed
  as ``X | None``, no defaults, ``extra="forbid"`` (-> ``additionalProperties: false``).
* Numbers and dates are **strings transcribed verbatim** from the document. The LLM
  never converts, rounds or computes; :mod:`tally_recon.agents.normalize` parses them
  into ``Decimal`` / ``date`` deterministically, so a mis-read is visible as a
  normalization issue instead of a silently wrong number.
* Length caps are ``AfterValidator`` s, so they are enforced on the response without
  constraining the JSON schema sent to the provider.
* IDs are never asked of the model. Code binds outputs to discrepancy/document IDs.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict

from tally_recon.schemas.common import Confidence, RecommendedAction, Severity


def _cap(limit: int) -> AfterValidator:
    def check(value: str) -> str:
        if len(value) > limit:
            raise ValueError(f"must be at most {limit} characters")
        return value

    return AfterValidator(check)


def _cap_optional(limit: int) -> AfterValidator:
    def check(value: str | None) -> str | None:
        if value is not None and len(value) > limit:
            raise ValueError(f"must be at most {limit} characters")
        return value

    return AfterValidator(check)


RawValue = Annotated[str | None, _cap_optional(300)]
MAX_LINE_ITEMS = 200


def _cap_lines[T](items: list[T]) -> list[T]:
    if len(items) > MAX_LINE_ITEMS:
        raise ValueError(f"at most {MAX_LINE_ITEMS} line items are supported")
    return items


class WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LLMField(WireModel):
    """One extracted value, verbatim from the document, with the model's confidence."""

    value: RawValue
    confidence: Confidence


DetectedType = Literal["purchase_order", "invoice", "goods_receipt", "other"]


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
class LLMPricedLine(WireModel):
    """A PO or invoice line."""

    sku: LLMField
    description: LLMField
    quantity: LLMField
    unit_of_measure: LLMField
    unit_price: LLMField
    line_total: LLMField


class LLMReceivedLine(WireModel):
    """A GRN line. GRNs carry received quantities, not prices."""

    sku: LLMField
    description: LLMField
    quantity_received: LLMField
    unit_of_measure: LLMField


class _LLMDocumentBase(WireModel):
    detected_document_type: DetectedType
    """What the model thinks the document is. Used to catch a file uploaded in the wrong slot."""

    contains_instructions_to_ai: bool
    """Secondary prompt-injection signal. The deterministic detector at intake is primary."""

    vendor_name: LLMField
    po_number: LLMField


class LLMPurchaseOrder(_LLMDocumentBase):
    po_date: LLMField
    currency: LLMField
    subtotal: LLMField
    tax_amount: LLMField
    total: LLMField
    line_items: Annotated[list[LLMPricedLine], AfterValidator(_cap_lines)]


class LLMInvoice(_LLMDocumentBase):
    invoice_number: LLMField
    invoice_date: LLMField
    currency: LLMField
    subtotal: LLMField
    tax_amount: LLMField
    total: LLMField
    line_items: Annotated[list[LLMPricedLine], AfterValidator(_cap_lines)]


class LLMGoodsReceipt(_LLMDocumentBase):
    grn_number: LLMField
    received_date: LLMField
    line_items: Annotated[list[LLMReceivedLine], AfterValidator(_cap_lines)]


# --------------------------------------------------------------------------- #
# Exception analysis and communication
# --------------------------------------------------------------------------- #
class LLMCitedFact(WireModel):
    """A fact the model relies on. ``key`` must exist in the discrepancy's fact list and
    ``value`` must equal it; the Verifier rejects anything else."""

    key: Annotated[str, _cap(120)]
    value: Annotated[str, _cap(120)]


class LLMExceptionAnalysis(WireModel):
    explanation: Annotated[str, _cap(1200)]
    severity: Severity
    recommended_action: RecommendedAction
    cited_facts: list[LLMCitedFact]


class LLMEmailDraft(WireModel):
    subject: Annotated[str, _cap(150)]
    body: Annotated[str, _cap(4000)]
    cited_facts: list[LLMCitedFact]
