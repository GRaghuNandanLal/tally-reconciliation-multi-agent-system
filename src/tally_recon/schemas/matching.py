"""Inputs and outputs of the deterministic Matching Agent (no LLM involved).

A :class:`Discrepancy` carries a list of :class:`Fact` s. Facts are the **only**
values downstream LLM agents may cite; the Verifier checks every number in an
explanation or email against them.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, NonNegativeInt, PositiveInt, StringConstraints, model_validator

from tally_recon.schemas.common import FrozenModel, RecommendedAction, Severity


class MatchTolerances(FrozenModel):
    price_pct: Annotated[Decimal, Field(ge=0, le=50)] = Decimal("2.0")
    """Invoice unit price may differ from PO unit price by at most this percent (inclusive)."""
    quantity_abs: Annotated[Decimal, Field(ge=0)] = Decimal("0")
    """Billed quantity may exceed received quantity by at most this much (default: exact)."""
    amount_abs: Annotated[Decimal, Field(ge=0)] = Decimal("0.01")
    """Rounding allowance when re-computing line totals, tax and grand totals."""
    duplicate_window_days: PositiveInt = 30
    """Same vendor + same total within this many days counts as a possible duplicate."""


class DiscrepancyType(StrEnum):
    # 3-way match findings
    PRICE_VARIANCE = "price_variance"
    QUANTITY_VARIANCE = "quantity_variance"
    MISSING_GRN = "missing_grn"
    ITEM_NOT_ON_PO = "item_not_on_po"
    DUPLICATE_INVOICE = "duplicate_invoice"
    CURRENCY_MISMATCH = "currency_mismatch"
    ARITHMETIC_ERROR = "arithmetic_error"
    PO_NUMBER_MISMATCH = "po_number_mismatch"
    # Data quality findings
    MISSING_FIELD = "missing_field"
    INVALID_QUANTITY = "invalid_quantity"
    DUPLICATE_LINE_ITEM = "duplicate_line_item"
    # Pipeline findings surfaced for review instead of crashing the run
    SUSPECTED_PROMPT_INJECTION = "suspected_prompt_injection"
    READ_FROM_IMAGE = "read_from_image"
    """A photo or scan: a person must compare the values with the original."""
    PROCESSING_FAILED = "processing_failed"
    """A document or line could not be processed (intake, extraction or matching failure)."""


class DiscrepancyPolicy(FrozenModel):
    severity_floor: Severity
    allowed_actions: frozenset[RecommendedAction]


_A = RecommendedAction
DISCREPANCY_POLICY: dict[DiscrepancyType, DiscrepancyPolicy] = {
    t: DiscrepancyPolicy(severity_floor=sev, allowed_actions=frozenset(acts))
    for t, sev, acts in [
        (DiscrepancyType.PRICE_VARIANCE, Severity.LOW,
         {_A.APPROVE, _A.HOLD, _A.REJECT, _A.REQUEST_CREDIT_NOTE}),
        (DiscrepancyType.QUANTITY_VARIANCE, Severity.MEDIUM,
         {_A.HOLD, _A.REJECT, _A.REQUEST_CREDIT_NOTE}),
        (DiscrepancyType.MISSING_GRN, Severity.MEDIUM, {_A.HOLD, _A.REJECT}),
        (DiscrepancyType.ITEM_NOT_ON_PO, Severity.MEDIUM,
         {_A.HOLD, _A.REJECT, _A.REQUEST_CREDIT_NOTE}),
        (DiscrepancyType.DUPLICATE_INVOICE, Severity.HIGH, {_A.HOLD, _A.REJECT}),
        (DiscrepancyType.CURRENCY_MISMATCH, Severity.HIGH, {_A.HOLD, _A.REJECT}),
        (DiscrepancyType.ARITHMETIC_ERROR, Severity.MEDIUM,
         {_A.HOLD, _A.REJECT, _A.REQUEST_CREDIT_NOTE}),
        (DiscrepancyType.PO_NUMBER_MISMATCH, Severity.MEDIUM, {_A.HOLD, _A.REJECT}),
        (DiscrepancyType.MISSING_FIELD, Severity.MEDIUM, {_A.HOLD, _A.REJECT}),
        (DiscrepancyType.INVALID_QUANTITY, Severity.MEDIUM, {_A.HOLD, _A.REJECT}),
        (DiscrepancyType.DUPLICATE_LINE_ITEM, Severity.MEDIUM,
         {_A.HOLD, _A.REJECT, _A.REQUEST_CREDIT_NOTE}),
        (DiscrepancyType.SUSPECTED_PROMPT_INJECTION, Severity.HIGH, {_A.HOLD, _A.REJECT}),
        (DiscrepancyType.READ_FROM_IMAGE, Severity.MEDIUM, {_A.APPROVE, _A.HOLD, _A.REJECT}),
        (DiscrepancyType.PROCESSING_FAILED, Severity.HIGH, {_A.HOLD}),
    ]
}  # fmt: skip
"""Guard-rails the Verifier enforces on the Analyst: it may raise severity above the
floor but never below it, and may only recommend an allowed action."""


class InvoiceFingerprint(FrozenModel):
    """A previously processed invoice, used for duplicate detection.

    Matching is a pure function: the app passes fingerprints loaded from earlier
    runs; the evaluation harness passes the ledger generated with each set.
    """

    vendor_key: Annotated[str, Field(min_length=1, max_length=200)]
    """Normalized vendor name (case-folded, punctuation and legal suffixes removed)."""
    invoice_number: Annotated[str, Field(max_length=500)] | None
    invoice_date: date | None
    total: Decimal | None
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] | None


class FactKind(StrEnum):
    AMOUNT = "amount"
    QUANTITY = "quantity"
    PERCENT = "percent"
    COUNT = "count"
    DATE = "date"
    CURRENCY = "currency"
    TEXT = "text"


FactKey = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_.\[\]]{0,119}$")]


class Fact(FrozenModel):
    """A value computed or read by the matcher, rendered canonically.

    Numeric kinds use plain decimal strings (``"1250.00"``, ``"5.00"``), dates use
    ISO-8601. The Verifier compares numbers numerically, so ``"1,250"`` in prose
    still matches ``"1250.00"``.
    """

    key: FactKey  # e.g. "invoice.line[2].unit_price", "variance_pct"
    value: Annotated[str, Field(max_length=120)]
    kind: FactKind


class LineRef(FrozenModel):
    sku: Annotated[str, Field(max_length=500)] | None = None
    po_line_no: PositiveInt | None = None
    invoice_line_no: PositiveInt | None = None
    grn_line_no: PositiveInt | None = None


DiscrepancyId = Annotated[str, StringConstraints(pattern=r"^d_[0-9a-f]{16}$")]


class Discrepancy(FrozenModel):
    id: DiscrepancyId
    """Deterministic: hash of (type, line reference). Same input -> same id across reruns."""
    type: DiscrepancyType
    line: LineRef | None
    """``None`` for header-level findings (currency, duplicate invoice, totals)."""
    facts: tuple[Fact, ...]
    summary: Annotated[str, Field(max_length=500)]
    """Deterministic template sentence. Shown verbatim when the analysis fails verification."""

    @model_validator(mode="after")
    def _unique_fact_keys(self) -> Self:
        keys = [f.key for f in self.facts]
        if len(keys) != len(set(keys)):
            raise ValueError("fact keys must be unique within a discrepancy")
        return self

    @property
    def policy(self) -> DiscrepancyPolicy:
        return DISCREPANCY_POLICY[self.type]


class LineMatchStatus(StrEnum):
    MATCHED = "matched"
    DISCREPANCY = "discrepancy"
    UNMATCHED = "unmatched"  # could not be paired with a PO line


class LineMatch(FrozenModel):
    line: LineRef
    ordered_qty: Decimal | None
    received_qty: Decimal | None
    billed_qty: Decimal | None
    po_unit_price: Decimal | None
    invoice_unit_price: Decimal | None
    status: LineMatchStatus
    discrepancy_ids: tuple[DiscrepancyId, ...] = ()


class MatchStatus(StrEnum):
    CLEAN = "clean"
    """All three documents present and no discrepancies."""
    EXCEPTIONS = "exceptions"
    """At least one discrepancy needs a human decision."""
    INCOMPLETE = "incomplete"
    """A document failed intake/extraction; findings that depend on it were not computed."""


class MatchResult(FrozenModel):
    status: MatchStatus
    tolerances: MatchTolerances
    line_matches: tuple[LineMatch, ...]
    discrepancies: tuple[Discrepancy, ...]
    suppressions: tuple[Annotated[str, Field(max_length=200)], ...] = ()
    """Checks deliberately skipped and why (e.g. price checks under a currency mismatch)."""
    lines_failed: NonNegativeInt = 0
    """Lines the matcher could not evaluate (``MATCHING_FAILED``); each also yields a
    ``PROCESSING_FAILED`` discrepancy for review."""

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        ids = [d.id for d in self.discrepancies]
        if len(ids) != len(set(ids)):
            raise ValueError("discrepancy ids must be unique")
        if self.status is MatchStatus.CLEAN and self.discrepancies:
            raise ValueError("a CLEAN result cannot carry discrepancies")
        if self.status is MatchStatus.EXCEPTIONS and not self.discrepancies:
            raise ValueError("an EXCEPTIONS result must carry discrepancies")
        return self
