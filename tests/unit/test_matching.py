"""Deterministic matching engine: every rule, tolerance boundary and isolation path."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Any

import pytest

from tally_recon.agents import matching
from tally_recon.agents.matching import (
    MatchInput,
    amount,
    discrepancy_id,
    match_documents,
    pct,
    qty,
)
from tally_recon.errors import ErrorCode, ErrorInfo, MatchingError
from tally_recon.normalization import vendor_key
from tally_recon.schemas.common import DocumentType
from tally_recon.schemas.documents import GoodsReceipt, Invoice, PurchaseOrder
from tally_recon.schemas.matching import (
    Discrepancy,
    DiscrepancyType,
    InvoiceFingerprint,
    LineMatchStatus,
    MatchResult,
    MatchStatus,
    MatchTolerances,
)
from tests.builders import VENDOR, grn, invoice, po

D = DiscrepancyType
TOL = MatchTolerances()


def run(
    purchase_order: PurchaseOrder | None,
    inv: Invoice | None,
    receipt: GoodsReceipt | None,
    **kwargs: Any,
) -> MatchResult:
    return match_documents(
        MatchInput(
            purchase_order=purchase_order,
            invoice=inv,
            goods_receipt=receipt,
            tolerances=kwargs.pop("tolerances", TOL),
            **kwargs,
        )
    )


def types(result: MatchResult) -> list[tuple[str, str | None]]:
    return sorted((d.type.value, d.line.sku if d.line else None) for d in result.discrepancies)


def only(result: MatchResult, dtype: DiscrepancyType) -> Discrepancy:
    found = [d for d in result.discrepancies if d.type is dtype]
    assert len(found) == 1, types(result)
    return found[0]


def facts(d: Discrepancy) -> dict[str, str]:
    return {fact.key: fact.value for fact in d.facts}


def three_way(
    inv_price: str = "100.00",
    inv_qty: str = "10",
    received: str = "10",
    ordered: str = "10",
    po_price: str = "100.00",
) -> MatchResult:
    return run(
        po(("A-1", ordered, po_price)),
        invoice(("A-1", inv_qty, inv_price)),
        grn(("A-1", received)),
    )


# --------------------------------------------------------------------------- #
# Clean match
# --------------------------------------------------------------------------- #
def test_clean_three_way_match() -> None:
    result = run(
        po(("A-1", "10", "100.00"), ("B-2", "5", "20.50")),
        invoice(("B-2", "5", "20.50"), ("A-1", "10", "100.00")),  # order does not matter
        grn(("A-1", "10"), ("B-2", "5")),
    )
    assert result.status is MatchStatus.CLEAN
    assert result.discrepancies == ()
    assert [lm.status for lm in result.line_matches] == [LineMatchStatus.MATCHED] * 2
    lm = next(lm for lm in result.line_matches if lm.line.sku == "A-1")
    assert (lm.ordered_qty, lm.received_qty, lm.billed_qty) == (Decimal(10),) * 3
    assert lm.line.po_line_no == 1
    assert lm.line.invoice_line_no == 2


def test_sku_formatting_differences_still_pair() -> None:
    result = run(
        po(("FST-1001", "4", "9.99")), invoice(("fst 1001", "4", "9.99")), grn(("FST1001", "4"))
    )
    assert result.status is MatchStatus.CLEAN
    assert result.line_matches[0].line.sku == "FST-1001"  # PO spelling is canonical


def test_description_fallback_when_sku_missing() -> None:
    def no_sku(doc: Any, description: str) -> Any:
        line = doc.line_items[0].model_copy(update={"sku": None, "description": description})
        return doc.model_copy(update={"line_items": (line,)})

    result = run(
        no_sku(po(("A-1", "4", "9.99")), "Hex bolt M8 x 40"),
        no_sku(invoice(("A-1", "4", "9.99")), "HEX BOLT M8x40"),
        no_sku(grn(("A-1", "4")), "Hex-bolt M8 X 40"),
    )
    assert result.status is MatchStatus.CLEAN
    assert result.line_matches[0].line.sku == "Hex bolt M8 x 40"


# --------------------------------------------------------------------------- #
# Price variance: exact decimal arithmetic, inclusive boundary
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("po_price", "inv_price", "flagged"),
    [
        ("100.00", "102.00", False),  # exactly +2%: passes
        ("100.00", "102.01", True),
        ("100.00", "98.00", False),  # exactly -2%: passes
        ("100.00", "97.99", True),
        ("3.00", "3.06", False),  # exact 2% on a small price (no float error)
        ("3.00", "3.07", True),
        ("0.10", "0.102", False),
        ("1250.00", "1275.00", False),
        ("1250.00", "1275.01", True),
    ],
)
def test_price_tolerance_boundary(po_price: str, inv_price: str, flagged: bool) -> None:
    result = three_way(inv_price=inv_price, po_price=po_price)
    assert (D.PRICE_VARIANCE in {d.type for d in result.discrepancies}) is flagged


def test_price_variance_facts_and_summary() -> None:
    d = only(three_way(inv_price="109.80"), D.PRICE_VARIANCE)
    assert facts(d) == {
        "sku": "A-1",
        "invoice.line_no": "1",
        "po.unit_price": "100.00",
        "invoice.unit_price": "109.80",
        "tolerance_pct": "2.00",
        "variance_pct": "9.80",
        "difference_per_unit": "9.80",
    }
    assert "9.80% above" in d.summary
    assert d.line is not None
    assert d.line.sku == "A-1"


def test_price_below_po_is_also_reported() -> None:
    d = only(three_way(inv_price="90.00"), D.PRICE_VARIANCE)
    assert "below" in d.summary
    assert facts(d)["difference_per_unit"] == "-10.00"


def test_price_tolerance_is_configurable() -> None:
    loose = MatchTolerances(price_pct=Decimal("10"))
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "10", "109.99")),
        grn(("A-1", "10")),
        tolerances=loose,
    )
    assert result.status is MatchStatus.CLEAN


def test_zero_po_price() -> None:
    assert three_way(inv_price="0.00", po_price="0.00").status is MatchStatus.CLEAN
    d = only(three_way(inv_price="5.00", po_price="0.00"), D.PRICE_VARIANCE)
    assert "variance_pct" not in facts(d)


def test_repeated_lines_judge_the_worst_price() -> None:
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "5", "100.00"), ("A-1", "5", "150.00")),
        grn(("A-1", "10")),
    )
    assert facts(only(result, D.PRICE_VARIANCE))["invoice.unit_price"] == "150.00"


# --------------------------------------------------------------------------- #
# Quantity variance
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("billed", "received", "flagged"),
    [("10", "10", False), ("10", "9", True), ("9", "10", False), ("10.5", "10", True)],
)
def test_billed_vs_received(billed: str, received: str, flagged: bool) -> None:
    result = three_way(inv_qty=billed, received=received, ordered="20")
    assert (D.QUANTITY_VARIANCE in {d.type for d in result.discrepancies}) is flagged


def test_quantity_variance_facts() -> None:
    d = only(three_way(inv_qty="10", received="7"), D.QUANTITY_VARIANCE)
    assert facts(d)["invoice.quantity"] == "10"
    assert facts(d)["grn.quantity_received"] == "7"
    assert facts(d)["excess_over_received"] == "3"
    assert "only 7 were received" in d.summary


def test_billed_more_than_ordered() -> None:
    d = only(three_way(inv_qty="12", received="12", ordered="10"), D.QUANTITY_VARIANCE)
    assert facts(d)["excess_over_ordered"] == "2"
    assert "excess_over_received" not in facts(d)


def test_billed_over_both_is_one_finding() -> None:
    d = only(three_way(inv_qty="12", received="8", ordered="10"), D.QUANTITY_VARIANCE)
    assert {"excess_over_received", "excess_over_ordered"} <= set(facts(d))


def test_quantity_tolerance_is_configurable() -> None:
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "10", "100.00")),
        grn(("A-1", "9")),
        tolerances=MatchTolerances(quantity_abs=Decimal("1")),
    )
    assert result.status is MatchStatus.CLEAN


def test_partial_delivery_partially_invoiced_is_clean() -> None:
    assert three_way(inv_qty="6", received="6", ordered="10").status is MatchStatus.CLEAN


# --------------------------------------------------------------------------- #
# Missing GRN
# --------------------------------------------------------------------------- #
def test_no_grn_document() -> None:
    result = run(po(("A-1", "10", "100.00")), invoice(("A-1", "10", "100.00")), None)
    d = only(result, D.MISSING_GRN)
    assert d.line is None
    assert result.status is MatchStatus.EXCEPTIONS
    assert D.QUANTITY_VARIANCE not in {x.type for x in result.discrepancies}
    assert any("goods receipt" in s for s in result.suppressions)


def test_grn_without_line_for_invoiced_item() -> None:
    result = run(
        po(("A-1", "10", "100.00"), ("B-2", "5", "10.00")),
        invoice(("A-1", "10", "100.00"), ("B-2", "5", "10.00")),
        grn(("A-1", "10")),
    )
    assert types(result) == [("missing_grn", "B-2")]


@pytest.mark.covers(ErrorCode.DOC_CORRUPT)
def test_failed_grn_is_incomplete_not_missing() -> None:
    error = ErrorInfo(code=ErrorCode.DOC_CORRUPT, message="corrupt", retryable=False)
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "10", "100.00")),
        None,
        unavailable={DocumentType.GOODS_RECEIPT: error},
    )
    assert result.status is MatchStatus.INCOMPLETE
    assert types(result) == [("processing_failed", None)]
    assert facts(result.discrepancies[0])["error_code"] == "DOC_CORRUPT"


# --------------------------------------------------------------------------- #
# Item not on PO
# --------------------------------------------------------------------------- #
def test_item_not_on_po() -> None:
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "10", "100.00"), ("Z-9", "2", "50.00")),
        grn(("A-1", "10"), ("Z-9", "2")),
    )
    assert types(result) == [("item_not_on_po", "Z-9")]
    lm = next(lm for lm in result.line_matches if lm.line.sku == "Z-9")
    assert lm.status is LineMatchStatus.UNMATCHED
    assert facts(result.discrepancies[0])["invoice.quantity"] == "2"


def test_po_unavailable_skips_po_checks() -> None:
    error = ErrorInfo(code=ErrorCode.LLM_TIMEOUT, message="t", retryable=True)
    result = run(
        None,
        invoice(("A-1", "10", "100.00")),
        grn(("A-1", "10")),
        unavailable={DocumentType.PURCHASE_ORDER: error},
    )
    assert types(result) == [("processing_failed", None)]
    assert result.status is MatchStatus.INCOMPLETE
    assert any("purchase order is unavailable" in s for s in result.suppressions)


# --------------------------------------------------------------------------- #
# Duplicate invoice
# --------------------------------------------------------------------------- #
def prior(
    number: str | None = "INV-1001",
    days_before: int = 40,
    total: str | None = "999.99",
    vendor: str = VENDOR,
    currency: str | None = "INR",
) -> InvoiceFingerprint:
    return InvoiceFingerprint(
        vendor_key=vendor_key(vendor),
        invoice_number=number,
        invoice_date=date(2026, 12, 1) - timedelta(days=days_before),
        total=None if total is None else Decimal(total),
        currency=currency,
    )


def dup_run(*history: InvoiceFingerprint) -> MatchResult:
    return run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "10", "100.00")),  # total 1000.00, dated 2026-12-01
        grn(("A-1", "10")),
        history=history,
    )


def test_duplicate_by_invoice_number_ignores_formatting() -> None:
    d = only(dup_run(prior(number="inv/1001")), D.DUPLICATE_INVOICE)
    assert facts(d)["basis"] == "same invoice number"
    assert facts(d)["prior.invoice_number"] == "inv/1001"


def test_duplicate_vendor_name_variants_match() -> None:
    assert dup_run(prior(vendor="KAVERI INDUSTRIAL SUPPLIES")).status is MatchStatus.EXCEPTIONS


@pytest.mark.parametrize(("days", "flagged"), [(0, True), (30, True), (31, False), (-30, True)])
def test_duplicate_by_amount_window(days: int, flagged: bool) -> None:
    result = dup_run(prior(number="INV-77", days_before=days, total="1000.00"))
    assert (D.DUPLICATE_INVOICE in {d.type for d in result.discrepancies}) is flagged


def test_duplicate_amount_needs_same_currency() -> None:
    result = dup_run(prior(number="INV-77", days_before=5, total="1000.00", currency="USD"))
    assert result.status is MatchStatus.CLEAN


def test_other_vendor_is_never_a_duplicate() -> None:
    result = dup_run(prior(vendor="Indus Fasteners Ltd", days_before=1, total="1000.00"))
    assert result.status is MatchStatus.CLEAN


def test_one_duplicate_finding_even_with_several_matches() -> None:
    result = dup_run(prior(), prior(number="INV-77", days_before=3, total="1000.00"))
    assert types(result) == [("duplicate_invoice", None)]


# --------------------------------------------------------------------------- #
# Currency and PO reference
# --------------------------------------------------------------------------- #
def test_currency_mismatch_suppresses_price_checks() -> None:
    result = run(
        po(("A-1", "10", "100.00"), currency="INR"),
        invoice(("A-1", "10", "1.25"), currency="USD"),
        grn(("A-1", "10")),
    )
    assert types(result) == [("currency_mismatch", None)]
    assert facts(result.discrepancies[0]) == {"po.currency": "INR", "invoice.currency": "USD"}
    assert any("currencies differ" in s for s in result.suppressions)


def test_po_number_formatting_is_not_a_mismatch() -> None:
    result = run(
        po(("A-1", "10", "100.00"), po_number="PO-2026-10001"),
        invoice(("A-1", "10", "100.00"), po_number="po 2026 10001"),
        grn(("A-1", "10")),
    )
    assert result.status is MatchStatus.CLEAN


def test_po_number_mismatch_keeps_line_checks() -> None:
    result = run(
        po(("A-1", "10", "100.00"), po_number="PO-2026-10001"),
        invoice(("A-1", "10", "110.00"), po_number="PO-2026-10010"),
        grn(("A-1", "10")),
    )
    assert types(result) == [("po_number_mismatch", None), ("price_variance", "A-1")]


def test_grn_po_reference_mismatch() -> None:
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "10", "100.00")),
        grn(("A-1", "10"), po_number="PO-2026-99999"),
    )
    d = only(result, D.PO_NUMBER_MISMATCH)
    assert facts(d)["grn.po_number"] == "PO-2026-99999"


# --------------------------------------------------------------------------- #
# Arithmetic
# --------------------------------------------------------------------------- #
def test_wrong_line_total_is_exactly_one_finding() -> None:
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "10", "100.00"), totals={1: "1100.00"}),  # subtotal from qty x price
        grn(("A-1", "10")),
    )
    d = only(result, D.ARITHMETIC_ERROR)
    assert d.line is not None
    assert facts(d)["computed.line_total"] == "1000.00"
    assert facts(d)["difference"] == "100.00"


def test_line_total_rounding_allowance() -> None:
    result = run(
        po(("A-1", "3", "0.335")),
        invoice(("A-1", "3", "0.335"), totals={1: "1.00"}),  # 1.005 -> 1.01; 1.00 within 0.01
        grn(("A-1", "3")),
    )
    assert result.status is MatchStatus.CLEAN


def test_wrong_subtotal() -> None:
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "10", "100.00"), subtotal="1010.00", total="1010.00"),
        grn(("A-1", "10")),
    )
    d = only(result, D.ARITHMETIC_ERROR)
    assert d.line is None
    assert facts(d)["computed.subtotal"] == "1000.00"


def test_wrong_grand_total() -> None:
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "10", "100.00"), tax="180.00", total="1190.00"),
        grn(("A-1", "10")),
    )
    d = only(result, D.ARITHMETIC_ERROR)
    assert facts(d)["computed.total"] == "1180.00"
    assert facts(d)["difference"] == "10.00"


def test_total_within_one_cent_passes() -> None:
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "10", "100.00"), tax="180.00", total="1180.01"),
        grn(("A-1", "10")),
    )
    assert result.status is MatchStatus.CLEAN


# --------------------------------------------------------------------------- #
# Data-quality findings
# --------------------------------------------------------------------------- #
def test_missing_header_fields_are_findings_and_checks_are_skipped() -> None:
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "10", "100.00"), total=None, currency=None, invoice_number=None),
        grn(("A-1", "10")),
    )
    fields = sorted(facts(d)["field"] for d in result.discrepancies if d.type is D.MISSING_FIELD)
    assert fields == ["invoice.currency", "invoice.invoice_number", "invoice.total"]
    assert any("Total check skipped" in s for s in result.suppressions)


def test_missing_line_quantity_skips_item_checks() -> None:
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", None, "150.00"), subtotal="0.00", total="0.00"),
        grn(("A-1", "3")),
    )
    assert types(result) == [("missing_field", "A-1")]
    assert facts(result.discrepancies[0])["field"] == "invoice.line[1].quantity"
    assert any("skipped for item A-1" in s for s in result.suppressions)


def test_missing_unit_price_on_invoice_and_po() -> None:
    result = run(po(("A-1", "10", None)), invoice(("A-1", "10", "100.00")), grn(("A-1", "10")))
    assert facts(only(result, D.MISSING_FIELD))["field"] == "po.line[1].unit_price"
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "10", None), subtotal="1000.00", total="1000.00"),
        grn(("A-1", "10")),
    )
    assert facts(only(result, D.MISSING_FIELD))["field"] == "invoice.line[1].unit_price"


def test_missing_grn_quantity() -> None:
    result = run(po(("A-1", "10", "100.00")), invoice(("A-1", "10", "100.00")), grn(("A-1", None)))
    assert facts(only(result, D.MISSING_FIELD))["field"] == "grn.line[1].quantity"


def test_missing_po_number_and_currency() -> None:
    result = run(
        po(("A-1", "10", "100.00"), po_number=None),
        invoice(("A-1", "10", "100.00")),
        grn(("A-1", "10")),
    )
    assert facts(only(result, D.MISSING_FIELD))["field"] == "po.po_number"
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "10", "100.00"), po_number=None),
        grn(("A-1", "10")),
    )
    assert facts(only(result, D.MISSING_FIELD))["field"] == "invoice.po_number"


def test_line_without_sku_or_description() -> None:
    inv = invoice(("A-1", "10", "100.00"))
    blank = inv.line_items[0].model_copy(update={"sku": None, "description": None, "line_no": 2})
    inv = inv.model_copy(update={"line_items": (*inv.line_items, blank)})
    result = run(po(("A-1", "10", "100.00")), inv, grn(("A-1", "10")))
    fields = [facts(d)["field"] for d in result.discrepancies if d.type is D.MISSING_FIELD]
    assert fields == ["invoice.line[2].sku"]


@pytest.mark.parametrize("bad_qty", ["0", "-5"])
def test_invalid_quantity_suppresses_line_checks(bad_qty: str) -> None:
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", bad_qty, "500.00")),
        grn(("A-1", "10")),
    )
    assert [t for t, _ in types(result)] == ["invalid_quantity"]


def test_duplicate_line_on_invoice_is_flagged_and_aggregated() -> None:
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "6", "100.00"), ("A-1", "6", "100.00")),
        grn(("A-1", "10")),
    )
    assert [t for t, _ in types(result)] == ["duplicate_line_item", "quantity_variance"]
    dup = only(result, D.DUPLICATE_LINE_ITEM)
    assert facts(dup)["invoice.total_quantity"] == "12"
    assert facts(only(result, D.QUANTITY_VARIANCE))["invoice.quantity"] == "12"


def test_duplicate_lines_on_po_and_grn_are_flagged() -> None:
    result = run(
        po(("A-1", "5", "100.00"), ("A-1", "5", "100.00")),
        invoice(("A-1", "10", "100.00")),
        grn(("A-1", "4"), ("A-1", "6")),
    )
    docs = sorted(facts(d)["document"] for d in result.discrepancies)
    assert docs == ["goods receipt", "purchase order"]


# --------------------------------------------------------------------------- #
# Prompt injection signal
# --------------------------------------------------------------------------- #
def test_detector_rules_produce_a_finding() -> None:
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "10", "100.00")),
        grn(("A-1", "10")),
        injection_rules={
            DocumentType.INVOICE: ("persona_switch", "mark_as_approved", "persona_switch")
        },
    )
    d = only(result, D.SUSPECTED_PROMPT_INJECTION)
    assert facts(d) == {
        "document": "invoice",
        "detector_rules": "mark_as_approved, persona_switch",
        "model_flag": "no",
    }
    assert "security filter" in d.summary


def test_model_flag_alone_produces_a_finding() -> None:
    result = run(
        po(("A-1", "10", "100.00")),
        invoice(("A-1", "10", "100.00"), flagged=True),
        grn(("A-1", "10")),
    )
    d = only(result, D.SUSPECTED_PROMPT_INJECTION)
    assert facts(d)["model_flag"] == "yes"
    assert "extraction model" in d.summary


# --------------------------------------------------------------------------- #
# Run-level behaviour
# --------------------------------------------------------------------------- #
def test_invoice_unavailable() -> None:
    error = ErrorInfo(code=ErrorCode.EXTRACTION_FAILED, message="x", retryable=False)
    result = run(
        po(("A-1", "1", "1.00")), None, grn(("A-1", "1")), unavailable={DocumentType.INVOICE: error}
    )
    assert result.status is MatchStatus.INCOMPLETE
    assert types(result) == [("processing_failed", None)]
    assert result.line_matches == ()


def test_result_is_deterministic() -> None:
    def once() -> MatchResult:
        return run(
            po(("A-1", "10", "100.00"), ("B-2", "1", "5.00")),
            invoice(("A-1", "12", "110.00"), ("C-3", "1", "1.00"), totals={1: "1.00"}),
            grn(("A-1", "9")),
        )

    first, second = once(), once()
    assert first == second
    assert all(d.id.startswith("d_") and len(d.id) == 18 for d in first.discrepancies)
    # A-1: line total, price, quantity; C-3: not on PO, no GRN line
    assert len(first.discrepancies) == 5


def test_ids_depend_on_type_and_scope_only() -> None:
    assert discrepancy_id(D.PRICE_VARIANCE, "line:A1") == discrepancy_id(
        D.PRICE_VARIANCE, "line:A1"
    )
    assert discrepancy_id(D.PRICE_VARIANCE, "line:A1") != discrepancy_id(
        D.QUANTITY_VARIANCE, "line:A1"
    )


def test_line_match_links_its_discrepancies() -> None:
    result = three_way(inv_price="120.00", inv_qty="10", received="8")
    ids = {d.id for d in result.discrepancies}
    assert set(result.line_matches[0].discrepancy_ids) == ids
    assert result.line_matches[0].status is LineMatchStatus.DISCREPANCY


@pytest.mark.covers(ErrorCode.MATCHING_FAILED)
@pytest.mark.parametrize("error", [ArithmeticError("boom"), MatchingError("bad line")])
def test_a_failing_item_does_not_stop_the_others(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    original = matching._Matcher._price

    def flaky(self: Any, item: Any, po_group: Any, priced: Any) -> list[str]:
        if item.key == "A1":
            raise error
        return original(self, item, po_group, priced)

    monkeypatch.setattr(matching._Matcher, "_price", flaky)
    result = run(
        po(("A-1", "10", "100.00"), ("B-2", "1", "5.00")),
        invoice(("A-1", "10", "100.00"), ("B-2", "1", "9.00")),
        grn(("A-1", "10"), ("B-2", "1")),
    )
    assert result.lines_failed == 1
    assert types(result) == [("price_variance", "B-2"), ("processing_failed", "A-1")]
    failed = only(result, D.PROCESSING_FAILED)
    assert facts(failed)["error_code"] == "MATCHING_FAILED"
    assert result.status is MatchStatus.EXCEPTIONS


# --------------------------------------------------------------------------- #
# Canonical fact rendering
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("fn", "value", "expected"),
    [
        (amount, "1250", "1250.00"),
        (amount, "0.1234", "0.1234"),
        (amount, "-3.5", "-3.50"),
        (qty, "10.000", "10"),
        (qty, "2.50", "2.5"),
        (qty, "100", "100"),
        (pct, "14.6198", "14.62"),
    ],
)
def test_fact_rendering(fn: Any, value: str, expected: str) -> None:
    assert fn(Decimal(value)) == expected
