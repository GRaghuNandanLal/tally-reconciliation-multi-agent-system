"""Shared types used by every schema module.

Money and quantities are ``Decimal`` everywhere. Floats never touch an amount.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    StringConstraints,
)


class FrozenModel(BaseModel):
    """Base for domain models: immutable, unknown fields rejected, defaults validated."""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)


def _require_finite(value: Decimal) -> Decimal:
    if not value.is_finite():
        raise ValueError("must be a finite number")
    return value


def _require_aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware (UTC)")
    return value


Money = Annotated[Decimal, Field(max_digits=18, decimal_places=4), AfterValidator(_require_finite)]
"""A currency amount. May be negative (credit notes); matching decides if that is valid."""

Quantity = Annotated[
    Decimal, Field(max_digits=14, decimal_places=4), AfterValidator(_require_finite)
]
"""A line quantity. Zero and negative values are representable so matching can flag them."""

CurrencyCode = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
"""ISO 4217 alphabetic code, e.g. ``INR``, ``USD``."""

Sha256Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)]
"""Any single extracted text field. Length-capped so a hostile document can't bloat state."""

UtcDatetime = Annotated[datetime, AfterValidator(_require_aware)]


class DocumentType(StrEnum):
    PURCHASE_ORDER = "purchase_order"
    INVOICE = "invoice"
    GOODS_RECEIPT = "goods_receipt"


class Confidence(StrEnum):
    """Extraction confidence the model reports for a single field."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


SEVERITY_RANK: dict[Severity, int] = {Severity.LOW: 0, Severity.MEDIUM: 1, Severity.HIGH: 2}


class RecommendedAction(StrEnum):
    APPROVE = "approve"
    HOLD = "hold"
    REJECT = "reject"
    REQUEST_CREDIT_NOTE = "request_credit_note"


class LLMUsage(FrozenModel):
    """Token and cost accounting. Add two usages with ``+``."""

    calls: NonNegativeInt = 0
    input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    cost_usd: Annotated[Decimal, Field(ge=0)] = Decimal("0")

    def __add__(self, other: LLMUsage) -> LLMUsage:
        return LLMUsage(
            calls=self.calls + other.calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
        )
