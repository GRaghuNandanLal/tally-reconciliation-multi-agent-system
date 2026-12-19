"""Small builders for domain and wire objects used across unit tests."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from tally_recon.schemas.common import Confidence
from tally_recon.schemas.documents import GoodsReceipt, Invoice, LineItem, PurchaseOrder
from tally_recon.schemas.llm import (
    LLMField,
    LLMGoodsReceipt,
    LLMInvoice,
    LLMPricedLine,
    LLMPurchaseOrder,
    LLMReceivedLine,
)
from tally_recon.schemas.matching import Discrepancy

SHA = "a" * 64
VENDOR = "Kaveri Industrial Supplies Pvt. Ltd."
PO_NO = "PO-2026-10001"

Line = tuple[str | None, str | None, str | None]
"""(sku, quantity, unit_price) as decimal strings; ``None`` for a missing value."""


def _d(value: str | None) -> Decimal | None:
    return None if value is None else Decimal(value)


def lines(
    *specs: Line, totals: dict[int, str] | None = None, priced: bool = True
) -> tuple[LineItem, ...]:
    out = []
    for i, (sku, q, p) in enumerate(specs, start=1):
        qty, price = _d(q), _d(p) if priced else None
        total: Decimal | None = None
        if totals and i in totals:
            total = Decimal(totals[i])
        elif priced and qty is not None and price is not None:
            total = (qty * price).quantize(Decimal("0.01"))
        out.append(
            LineItem(
                line_no=i,
                sku=sku,
                description=f"Item {sku}" if sku else None,
                quantity=qty,
                unit_of_measure="pcs",
                unit_price=price,
                line_total=total,
            )
        )
    return tuple(out)


def po(*specs: Line, currency: str = "INR", po_number: str | None = PO_NO) -> PurchaseOrder:
    items = lines(*specs)
    subtotal = sum((ln.line_total or Decimal(0) for ln in items), Decimal(0))
    return PurchaseOrder(
        source_sha256=SHA,
        vendor_name=VENDOR,
        po_number=po_number,
        po_date=date(2026, 11, 1),
        currency=currency,
        subtotal=subtotal,
        tax_amount=Decimal("0.00"),
        total=subtotal,
        line_items=items,
    )


def invoice(
    *specs: Line,
    currency: str | None = "INR",
    po_number: str | None = PO_NO,
    invoice_number: str | None = "INV-1001",
    invoice_date: date | None = date(2026, 12, 1),
    totals: dict[int, str] | None = None,
    subtotal: str | None = "auto",
    tax: str | None = "0.00",
    total: str | None = "auto",
    vendor: str | None = VENDOR,
    flagged: bool = False,
) -> Invoice:
    items = lines(*specs, totals=totals)
    computed = sum(
        (
            (ln.quantity * ln.unit_price).quantize(Decimal("0.01"))
            for ln in items
            if ln.quantity is not None and ln.unit_price is not None
        ),
        Decimal(0),
    )
    sub = computed if subtotal == "auto" else _d(subtotal)
    tax_amount = _d(tax)
    if total == "auto":
        grand = None if sub is None or tax_amount is None else sub + tax_amount
    else:
        grand = _d(total)
    return Invoice(
        source_sha256=SHA,
        vendor_name=vendor,
        po_number=po_number,
        invoice_number=invoice_number,
        invoice_date=invoice_date,
        currency=currency,
        subtotal=sub,
        tax_amount=tax_amount,
        total=grand,
        line_items=items,
        flagged_instructions_to_ai=flagged,
    )


def grn(*specs: tuple[str | None, str | None], po_number: str | None = PO_NO) -> GoodsReceipt:
    return GoodsReceipt(
        source_sha256=SHA,
        vendor_name=VENDOR,
        po_number=po_number,
        grn_number="GRN-1",
        received_date=date(2026, 11, 20),
        line_items=lines(*((sku, q, None) for sku, q in specs), priced=False),
    )


# --------------------------------------------------------------------------- #
# Wire (LLM output) builders
# --------------------------------------------------------------------------- #
def f(value: str | None, confidence: Confidence = Confidence.HIGH) -> LLMField:
    return LLMField(value=value, confidence=confidence)


def wire_line(sku: str, qty: str, price: str, total: str | None = None) -> LLMPricedLine:
    return LLMPricedLine(
        sku=f(sku),
        description=f(f"Item {sku}"),
        quantity=f(qty),
        unit_of_measure=f("pcs"),
        unit_price=f(price),
        line_total=f(total),
    )


def wire_po(**overrides: object) -> LLMPurchaseOrder:
    fields: dict[str, object] = {
        "detected_document_type": "purchase_order",
        "contains_instructions_to_ai": False,
        "vendor_name": f(VENDOR),
        "po_number": f(PO_NO),
        "po_date": f("01/11/2026"),
        "currency": f("INR"),
        "subtotal": f("1,000.00"),
        "tax_amount": f("0.00"),
        "total": f("1,000.00"),
        "line_items": [wire_line("A-1", "10", "100.00", "1,000.00")],
    }
    fields.update(overrides)
    return LLMPurchaseOrder.model_validate(fields)


def wire_invoice(**overrides: object) -> LLMInvoice:
    fields: dict[str, object] = {
        "detected_document_type": "invoice",
        "contains_instructions_to_ai": False,
        "vendor_name": f(VENDOR),
        "po_number": f(PO_NO),
        "invoice_number": f("INV-1001"),
        "invoice_date": f("01-Dec-2026"),
        "currency": f("₹"),
        "subtotal": f("1,000.00"),
        "tax_amount": f("180.00"),
        "total": f("1,180.00"),
        "line_items": [wire_line("A-1", "10", "100.00", "1,000.00")],
    }
    fields.update(overrides)
    return LLMInvoice.model_validate(fields)


def wire_grn(**overrides: object) -> LLMGoodsReceipt:
    fields: dict[str, object] = {
        "detected_document_type": "goods_receipt",
        "contains_instructions_to_ai": False,
        "vendor_name": f(VENDOR),
        "po_number": f(PO_NO),
        "grn_number": f("GRN-1"),
        "received_date": f("2026-11-20"),
        "line_items": [
            LLMReceivedLine(
                sku=f("A-1"),
                description=f("Item A-1"),
                quantity_received=f("10"),
                unit_of_measure=f("pcs"),
            )
        ],
    }
    fields.update(overrides)
    return LLMGoodsReceipt.model_validate(fields)


# --------------------------------------------------------------------------- #
# Real matcher findings (for agent tests)
# --------------------------------------------------------------------------- #
def finding(kind: str = "price") -> Discrepancy:
    """One discrepancy produced by the real matcher (never hand-built facts)."""
    from tally_recon.agents.matching import MatchInput, match_documents
    from tally_recon.schemas.matching import MatchTolerances

    specs = {
        "price": (("SKU-1", "10", "100.00"), ("SKU-1", "10", "105.00"), ("SKU-1", "10")),
        "short": (("SKU-1", "10", "100.00"), ("SKU-1", "10", "100.00"), ("SKU-1", "7")),
    }
    p, i, g = specs[kind]
    result = match_documents(
        MatchInput(
            purchase_order=po(p),
            invoice=invoice(i),
            goods_receipt=grn(g),
            tolerances=MatchTolerances(),
        )
    )
    (only,) = result.discrepancies
    return only
