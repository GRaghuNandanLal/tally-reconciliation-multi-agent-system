"""Intake results and normalized (typed) documents.

Flow: raw upload -> :class:`IntakeDocument` (validated, redacted text)
-> LLM wire schema (:mod:`tally_recon.schemas.llm`)
-> deterministic normalization -> :class:`PurchaseOrder` / :class:`Invoice` / :class:`GoodsReceipt`.

A field the normalizer cannot parse becomes ``None`` plus a :class:`NormalizationIssue`;
it never raises. Matching then decides what a missing value means.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from tally_recon.errors import ErrorInfo
from tally_recon.schemas.common import (
    Confidence,
    CurrencyCode,
    DocumentType,
    FrozenModel,
    LLMUsage,
    Money,
    Quantity,
    Sha256Hex,
    ShortText,
)

# --------------------------------------------------------------------------- #
# Intake
# --------------------------------------------------------------------------- #


class RedactionKind(StrEnum):
    BANK_ACCOUNT = "bank_account"
    IBAN = "iban"
    CARD_NUMBER = "card_number"  # 13-19 digits passing the Luhn check


class Redaction(FrozenModel):
    kind: RedactionKind
    count: PositiveInt


class InjectionFinding(FrozenModel):
    """A span that looks like an instruction aimed at the AI.

    Only the rule id and location are stored. The offending text is replaced with a
    placeholder before any LLM call and is never echoed back to the UI verbatim.
    """

    rule_id: Annotated[str, Field(max_length=64)]
    line_no: PositiveInt


class IntakeStatus(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class OcrInfo(FrozenModel):
    """The document (or part of it) was read from a picture, so values may be misread."""

    pages: PositiveInt
    confidence: Annotated[int, Field(ge=0, le=100)]
    unsure_words: NonNegativeInt


class IntakeDocument(FrozenModel):
    doc_type: DocumentType
    filename: Annotated[str, Field(max_length=255)]
    """Sanitised display name only; never used as a filesystem path."""
    sha256: Sha256Hex
    size_bytes: NonNegativeInt
    page_count: NonNegativeInt
    """0 for a rejected file, and for formats without fixed pages (Word)."""
    status: IntakeStatus
    error: ErrorInfo | None = None
    sanitized_text: str = ""
    """Redacted text with injection spans neutralised. The only text an LLM ever sees."""
    redactions: tuple[Redaction, ...] = ()
    injection_findings: tuple[InjectionFinding, ...] = ()
    ocr: OcrInfo | None = None


# --------------------------------------------------------------------------- #
# Normalized documents
# --------------------------------------------------------------------------- #


class NormalizationIssue(FrozenModel):
    """Why a field ended up ``None`` or was adjusted. Never contains the raw value."""

    field: Annotated[str, Field(max_length=120)]  # e.g. "line_items[2].unit_price"
    reason: Literal["missing", "unparseable_number", "unparseable_date", "unknown_currency"]


class LineItem(FrozenModel):
    line_no: PositiveInt
    """1-based position in the source document (stable reference for facts and UI)."""
    sku: ShortText | None
    description: ShortText | None
    quantity: Quantity | None
    unit_of_measure: ShortText | None
    unit_price: Money | None = None
    """``None`` on GRN lines, which carry no prices."""
    line_total: Money | None = None
    field_confidence: dict[str, Confidence] = Field(default_factory=dict)


class _NormalizedDocument(FrozenModel):
    source_sha256: Sha256Hex
    vendor_name: ShortText | None
    po_number: ShortText | None
    line_items: tuple[LineItem, ...]
    field_confidence: dict[str, Confidence] = Field(default_factory=dict)
    normalization_issues: tuple[NormalizationIssue, ...] = ()
    flagged_instructions_to_ai: bool = False


class PurchaseOrder(_NormalizedDocument):
    doc_type: Literal[DocumentType.PURCHASE_ORDER] = DocumentType.PURCHASE_ORDER
    po_date: date | None
    currency: CurrencyCode | None
    subtotal: Money | None
    tax_amount: Money | None
    total: Money | None


class Invoice(_NormalizedDocument):
    doc_type: Literal[DocumentType.INVOICE] = DocumentType.INVOICE
    invoice_number: ShortText | None
    invoice_date: date | None
    currency: CurrencyCode | None
    subtotal: Money | None
    tax_amount: Money | None
    total: Money | None


class GoodsReceipt(_NormalizedDocument):
    doc_type: Literal[DocumentType.GOODS_RECEIPT] = DocumentType.GOODS_RECEIPT
    grn_number: ShortText | None
    received_date: date | None


NormalizedDocument = Annotated[
    PurchaseOrder | Invoice | GoodsReceipt, Field(discriminator="doc_type")
]


class ExtractionOutcome(FrozenModel):
    """Per-document result of the extraction node: a typed document **or** a typed error."""

    doc_type: DocumentType
    document: NormalizedDocument | None = None
    error: ErrorInfo | None = None
    usage: LLMUsage = LLMUsage()

    @model_validator(mode="after")
    def _exactly_one_result(self) -> Self:
        if (self.document is None) == (self.error is None):
            raise ValueError("exactly one of `document` or `error` must be set")
        if self.document is not None and self.document.doc_type != self.doc_type:
            raise ValueError("document.doc_type does not match doc_type")
        return self
