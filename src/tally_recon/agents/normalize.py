"""Wire schema (verbatim strings from the LLM) -> typed domain documents.

Deterministic and total: an unparseable value becomes ``None`` plus a
``NormalizationIssue`` and never raises, so matching can decide what it means.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Literal

from tally_recon.normalization import (
    detect_decimal_comma,
    parse_currency,
    parse_date,
    parse_number,
)
from tally_recon.schemas.common import Confidence
from tally_recon.schemas.documents import (
    GoodsReceipt,
    Invoice,
    LineItem,
    NormalizationIssue,
    PurchaseOrder,
)
from tally_recon.schemas.llm import (
    LLMField,
    LLMGoodsReceipt,
    LLMInvoice,
    LLMPricedLine,
    LLMPurchaseOrder,
    LLMReceivedLine,
)

# Whole-number digits the domain types can hold: Money is (18, 4), Quantity is (14, 4).
# parse_number already rejects more than 4 decimal places.
MONEY_WHOLE_DIGITS = 14
QUANTITY_WHOLE_DIGITS = 10

Reason = Literal["missing", "unparseable_number", "unparseable_date", "unknown_currency"]


@dataclass
class _Collector:
    """Accumulates confidences and issues while one document is normalized."""

    decimal_comma: bool
    confidence: dict[str, Confidence] = field(default_factory=dict)
    issues: list[NormalizationIssue] = field(default_factory=list)

    def _note(self, path: str, f: LLMField) -> str | None:
        if f.confidence is not Confidence.HIGH:
            self.confidence[path] = f.confidence
        value = (f.value or "").strip()
        return value or None

    def _issue(self, path: str, reason: Reason) -> None:
        self.issues.append(NormalizationIssue(field=path, reason=reason))

    def text(self, path: str, f: LLMField, *, required: bool = False) -> str | None:
        value = self._note(path, f)
        if value is None and required:
            self._issue(path, "missing")
        return value

    def number(
        self,
        path: str,
        f: LLMField,
        *,
        required: bool = False,
        whole_digits: int = MONEY_WHOLE_DIGITS,
    ) -> Decimal | None:
        raw = self._note(path, f)
        if raw is None:
            if required:
                self._issue(path, "missing")
            return None
        value = parse_number(raw, decimal_comma=self.decimal_comma)
        if value is not None and abs(value) >= Decimal(10) ** whole_digits:
            value = None  # too large to be a real amount or quantity: treat as unreadable
        if value is None:
            self._issue(path, "unparseable_number")
        return value

    def date(self, path: str, f: LLMField, *, required: bool = False) -> date | None:
        raw = self._note(path, f)
        if raw is None:
            if required:
                self._issue(path, "missing")
            return None
        value = parse_date(raw)
        if value is None:
            self._issue(path, "unparseable_date")
        return value

    def currency(self, path: str, f: LLMField) -> str | None:
        raw = self._note(path, f)
        if raw is None:
            self._issue(path, "missing")
            return None
        value = parse_currency(raw)
        if value is None:
            self._issue(path, "unknown_currency")
        return value


def _numeric_raws(fields: list[LLMField]) -> list[str]:
    return [f.value for f in fields if f.value]


def _priced_lines(c: _Collector, lines: list[LLMPricedLine]) -> tuple[LineItem, ...]:
    out = []
    for i, ln in enumerate(lines, start=1):
        p = f"line_items[{i}]"
        out.append(
            LineItem(
                line_no=i,
                sku=c.text(f"{p}.sku", ln.sku),
                description=c.text(f"{p}.description", ln.description),
                quantity=c.number(
                    f"{p}.quantity", ln.quantity, required=True, whole_digits=QUANTITY_WHOLE_DIGITS
                ),
                unit_of_measure=c.text(f"{p}.unit_of_measure", ln.unit_of_measure),
                unit_price=c.number(f"{p}.unit_price", ln.unit_price, required=True),
                line_total=c.number(f"{p}.line_total", ln.line_total),
            )
        )
    return tuple(out)


def _received_lines(c: _Collector, lines: list[LLMReceivedLine]) -> tuple[LineItem, ...]:
    return tuple(
        LineItem(
            line_no=i,
            sku=c.text(f"line_items[{i}].sku", ln.sku),
            description=c.text(f"line_items[{i}].description", ln.description),
            quantity=c.number(
                f"line_items[{i}].quantity",
                ln.quantity_received,
                required=True,
                whole_digits=QUANTITY_WHOLE_DIGITS,
            ),
            unit_of_measure=c.text(f"line_items[{i}].unit_of_measure", ln.unit_of_measure),
        )
        for i, ln in enumerate(lines, start=1)
    )


def _priced_numeric_fields(lines: list[LLMPricedLine], *headers: LLMField) -> list[LLMField]:
    fields = list(headers)
    for ln in lines:
        fields += [ln.quantity, ln.unit_price, ln.line_total]
    return fields


def normalize_purchase_order(wire: LLMPurchaseOrder, source_sha256: str) -> PurchaseOrder:
    numeric = _priced_numeric_fields(wire.line_items, wire.subtotal, wire.tax_amount, wire.total)
    c = _Collector(decimal_comma=detect_decimal_comma(_numeric_raws(numeric)))
    lines = _priced_lines(c, wire.line_items)
    return PurchaseOrder(
        source_sha256=source_sha256,
        vendor_name=c.text("vendor_name", wire.vendor_name, required=True),
        po_number=c.text("po_number", wire.po_number, required=True),
        po_date=c.date("po_date", wire.po_date),
        currency=c.currency("currency", wire.currency),
        subtotal=c.number("subtotal", wire.subtotal),
        tax_amount=c.number("tax_amount", wire.tax_amount),
        total=c.number("total", wire.total, required=True),
        line_items=lines,
        field_confidence=c.confidence,
        normalization_issues=tuple(c.issues),
        flagged_instructions_to_ai=wire.contains_instructions_to_ai,
    )


def normalize_invoice(wire: LLMInvoice, source_sha256: str) -> Invoice:
    numeric = _priced_numeric_fields(wire.line_items, wire.subtotal, wire.tax_amount, wire.total)
    c = _Collector(decimal_comma=detect_decimal_comma(_numeric_raws(numeric)))
    lines = _priced_lines(c, wire.line_items)
    return Invoice(
        source_sha256=source_sha256,
        vendor_name=c.text("vendor_name", wire.vendor_name, required=True),
        po_number=c.text("po_number", wire.po_number, required=True),
        invoice_number=c.text("invoice_number", wire.invoice_number, required=True),
        invoice_date=c.date("invoice_date", wire.invoice_date, required=True),
        currency=c.currency("currency", wire.currency),
        subtotal=c.number("subtotal", wire.subtotal, required=True),
        tax_amount=c.number("tax_amount", wire.tax_amount, required=True),
        total=c.number("total", wire.total, required=True),
        line_items=lines,
        field_confidence=c.confidence,
        normalization_issues=tuple(c.issues),
        flagged_instructions_to_ai=wire.contains_instructions_to_ai,
    )


def normalize_goods_receipt(wire: LLMGoodsReceipt, source_sha256: str) -> GoodsReceipt:
    numeric = [ln.quantity_received for ln in wire.line_items]
    c = _Collector(decimal_comma=detect_decimal_comma(_numeric_raws(numeric)))
    lines = _received_lines(c, wire.line_items)
    return GoodsReceipt(
        source_sha256=source_sha256,
        vendor_name=c.text("vendor_name", wire.vendor_name),
        po_number=c.text("po_number", wire.po_number, required=True),
        grn_number=c.text("grn_number", wire.grn_number, required=True),
        received_date=c.date("received_date", wire.received_date),
        line_items=lines,
        field_confidence=c.confidence,
        normalization_issues=tuple(c.issues),
        flagged_instructions_to_ai=wire.contains_instructions_to_ai,
    )
