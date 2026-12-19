"""An "oracle extractor": builds the wire responses a perfect extraction model would
return for a generated set, by formatting the ground truth exactly as it is printed.

Purpose: test everything *downstream* of the LLM (normalization, parsing of each locale,
matching, injection flagging by intake) on all generated sets, without an API key.
It says nothing about real extraction accuracy, which only the live eval measures.
It always reports ``contains_instructions_to_ai=False``, so injection findings in an
echo run come from the deterministic intake detector alone.
"""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal

from datagen.catalog import VENDORS
from datagen.formatting import DateStyle, NumberStyle, fmt_amount, fmt_date, fmt_qty
from tally_recon.llm.scripted import ScriptedLLM
from tally_recon.schemas.common import Confidence
from tally_recon.schemas.documents import LineItem
from tally_recon.schemas.ground_truth import GroundTruthSet
from tally_recon.schemas.llm import (
    LLMField,
    LLMGoodsReceipt,
    LLMInvoice,
    LLMPricedLine,
    LLMPurchaseOrder,
    LLMReceivedLine,
)

# Mirrors datagen.render: the PO and GRN use the buyer's fixed house style.
PO_NUMBERS, PO_DATES, GRN_DATES = NumberStyle.WESTERN, DateStyle.DMY_SLASH, DateStyle.ISO


def _f(value: str | None) -> LLMField:
    return LLMField(value=value, confidence=Confidence.HIGH)


def _num(value: Decimal | None, fmt: Callable[[Decimal], str]) -> LLMField:
    return _f(None if value is None else fmt(value))


def _priced(lines: tuple[LineItem, ...], style: NumberStyle) -> list[LLMPricedLine]:
    return [
        LLMPricedLine(
            sku=_f(ln.sku),
            description=_f(ln.description),
            quantity=_num(ln.quantity, lambda q: fmt_qty(q, style)),
            unit_of_measure=_f(ln.unit_of_measure),
            unit_price=_num(ln.unit_price, lambda a: fmt_amount(a, style)),
            line_total=_num(ln.line_total, lambda a: fmt_amount(a, style)),
        )
        for ln in lines
    ]


def echo_purchase_order(gt: GroundTruthSet) -> LLMPurchaseOrder:
    po = gt.purchase_order

    def amt(a: Decimal) -> str:
        return fmt_amount(a, PO_NUMBERS)

    return LLMPurchaseOrder(
        detected_document_type="purchase_order",
        contains_instructions_to_ai=False,
        vendor_name=_f(po.vendor_name),
        po_number=_f(po.po_number),
        po_date=_f(fmt_date(po.po_date, PO_DATES) if po.po_date else None),
        currency=_f(po.currency),
        subtotal=_num(po.subtotal, amt),
        tax_amount=_num(po.tax_amount, amt),
        total=_num(po.total, amt),
        line_items=_priced(po.line_items, PO_NUMBERS),
    )


def echo_invoice(gt: GroundTruthSet) -> LLMInvoice:
    inv = gt.invoice
    vendor = next(v for v in VENDORS if v.id == gt.vendor_id)
    style = vendor.number_style

    def amt(a: Decimal) -> str:
        return fmt_amount(a, style)

    return LLMInvoice(
        detected_document_type="invoice",
        contains_instructions_to_ai=False,
        vendor_name=_f(inv.vendor_name),
        po_number=_f(inv.po_number),
        invoice_number=_f(inv.invoice_number),
        invoice_date=_f(
            fmt_date(inv.invoice_date, vendor.date_style) if inv.invoice_date else None
        ),
        currency=_f(inv.currency),
        subtotal=_num(inv.subtotal, amt),
        tax_amount=_num(inv.tax_amount, amt),
        total=_num(inv.total, amt),
        line_items=_priced(inv.line_items, style),
    )


def echo_goods_receipt(gt: GroundTruthSet) -> LLMGoodsReceipt | None:
    grn = gt.goods_receipt
    if grn is None:
        return None
    return LLMGoodsReceipt(
        detected_document_type="goods_receipt",
        contains_instructions_to_ai=False,
        vendor_name=_f(grn.vendor_name),
        po_number=_f(grn.po_number),
        grn_number=_f(grn.grn_number),
        received_date=_f(fmt_date(grn.received_date, GRN_DATES) if grn.received_date else None),
        line_items=[
            LLMReceivedLine(
                sku=_f(ln.sku),
                description=_f(ln.description),
                quantity_received=_num(ln.quantity, lambda q: fmt_qty(q, PO_NUMBERS)),
                unit_of_measure=_f(ln.unit_of_measure),
            )
            for ln in grn.line_items
        ],
    )


def echo_llm(gt: GroundTruthSet) -> ScriptedLLM:
    """A ``ScriptedLLM`` that answers each extraction call for this set perfectly."""
    grn = echo_goods_receipt(gt)
    return ScriptedLLM(
        {
            LLMPurchaseOrder: [echo_purchase_order(gt)],
            LLMInvoice: [echo_invoice(gt)],
            LLMGoodsReceipt: [grn] if grn is not None else [],
        }
    )
