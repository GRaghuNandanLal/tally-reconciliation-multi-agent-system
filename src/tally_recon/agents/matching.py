"""Matching Agent: deterministic 3-way match. No LLM, no I/O, no randomness.

``match_documents`` is a pure function of its input; the rules are tabled in
docs/architecture.md section 4.

Header rules
  * ``processing_failed``   a document failed intake/extraction (result is INCOMPLETE)
  * ``missing_field``       a value a check needs is absent or unparseable
  * ``currency_mismatch``   invoice currency != PO currency (suppresses price checks)
  * ``po_number_mismatch``  invoice or GRN PO reference != PO number
  * ``duplicate_invoice``   same vendor + invoice number in history, or same vendor +
                            same total within the duplicate window
  * ``arithmetic_error``    subtotal != sum(q2(qty x price)); subtotal + tax != total
  * ``missing_grn``         no GRN was provided
  * ``suspected_prompt_injection``  the intake detector or the extraction model flagged text
  * ``read_from_image``     the document was a photo or scan, so a person must check its values

Line rules (lines paired by normalized SKU; description when a SKU is missing)
  * ``duplicate_line_item``  the same item twice on one document (quantities are summed)
  * ``invalid_quantity``     quantity <= 0 (suppresses that item's other checks)
  * ``arithmetic_error``     printed line total != q2(qty x price)
  * ``item_not_on_po``       invoiced item absent from the PO
  * ``price_variance``       |invoice - PO| / PO x 100 > tolerance (exact Decimal; equal passes)
  * ``quantity_variance``    billed - received > tolerance, or billed - ordered > tolerance
  * ``missing_grn``          GRN provided but has no line for an invoiced item

Every finding carries canonical ``Fact`` values: the only numbers the analyst may cite.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from decimal import ROUND_HALF_UP, Decimal

import structlog

from tally_recon.errors import ErrorInfo, MatchingError
from tally_recon.normalization import reference_key, sku_key, vendor_key
from tally_recon.schemas.common import DocumentType
from tally_recon.schemas.documents import GoodsReceipt, Invoice, LineItem, OcrInfo, PurchaseOrder
from tally_recon.schemas.matching import (
    Discrepancy,
    DiscrepancyType,
    Fact,
    FactKind,
    InvoiceFingerprint,
    LineMatch,
    LineMatchStatus,
    LineRef,
    MatchResult,
    MatchStatus,
    MatchTolerances,
)

log = structlog.get_logger(__name__)

D = DiscrepancyType
K = FactKind
CENT = Decimal("0.01")
DOC_LABEL = {
    DocumentType.PURCHASE_ORDER: "purchase order",
    DocumentType.INVOICE: "invoice",
    DocumentType.GOODS_RECEIPT: "goods receipt",
}
DOC_KEY = {
    DocumentType.PURCHASE_ORDER: "po",
    DocumentType.INVOICE: "invoice",
    DocumentType.GOODS_RECEIPT: "grn",
}


@dataclass(frozen=True)
class MatchInput:
    purchase_order: PurchaseOrder | None
    invoice: Invoice | None
    goods_receipt: GoodsReceipt | None
    """``None`` and not in ``unavailable`` means no GRN was provided."""
    tolerances: MatchTolerances
    unavailable: Mapping[DocumentType, ErrorInfo] = field(default_factory=dict)
    """Documents that were uploaded but failed intake or extraction."""
    injection_rules: Mapping[DocumentType, tuple[str, ...]] = field(default_factory=dict)
    """Intake detector rule ids per document."""
    read_from_image: Mapping[DocumentType, OcrInfo] = field(default_factory=dict)
    history: Sequence[InvoiceFingerprint] = ()


# --------------------------------------------------------------------------- #
# Canonical rendering of fact values
# --------------------------------------------------------------------------- #
def q2(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def amount(value: Decimal) -> str:
    """``1250`` -> ``"1250.00"``; extra precision (``0.1234``) is kept, never rounded away."""
    rounded = q2(value)
    return f"{rounded:f}" if rounded == value else f"{value.normalize():f}"


def qty(value: Decimal) -> str:
    return f"{value.normalize():f}"


def pct(value: Decimal) -> str:
    return f"{q2(value):f}"


def discrepancy_id(dtype: DiscrepancyType, scope: str) -> str:
    return "d_" + hashlib.sha256(f"{dtype.value}|{scope}".encode()).hexdigest()[:16]


def _text(key: str, value: str) -> Fact:
    return Fact(key=key, value=value[:120], kind=K.TEXT)


# --------------------------------------------------------------------------- #
# Line grouping
# --------------------------------------------------------------------------- #
def item_key(line: LineItem) -> str | None:
    if line.sku and sku_key(line.sku):
        return sku_key(line.sku)
    if line.description:
        folded = "".join(ch for ch in line.description.casefold() if ch.isalnum())
        return f"desc:{folded}" if folded else None
    return None


@dataclass
class _Group:
    """All lines of one document that share an item key."""

    key: str
    lines: list[LineItem]

    @property
    def first(self) -> LineItem:
        return self.lines[0]

    @property
    def label(self) -> str:
        return self.first.sku or self.first.description or self.key

    @property
    def total_qty(self) -> Decimal | None:
        total = Decimal(0)
        for line in self.lines:
            if line.quantity is None:
                return None
            total += line.quantity
        return total


def group_lines(lines: Sequence[LineItem]) -> tuple[dict[str, _Group], list[LineItem]]:
    """Group lines by item key, preserving first-seen order. Also returns unkeyable lines."""
    groups: dict[str, _Group] = {}
    unkeyed: list[LineItem] = []
    for line in lines:
        key = item_key(line)
        if key is None:
            unkeyed.append(line)
        else:
            groups.setdefault(key, _Group(key, [])).lines.append(line)
    return groups, unkeyed


@dataclass(frozen=True)
class _Priced:
    """An invoice line whose quantity and price are known and valid."""

    line_no: int
    quantity: Decimal
    unit_price: Decimal
    line_total: Decimal | None


@dataclass(frozen=True)
class _Item:
    """One invoiced item and its counterparts, ready for the line rules."""

    key: str
    label: str
    ref: LineRef
    invoice: _Group
    po: _Group | None
    grn: _Group | None

    @property
    def base_facts(self) -> list[Fact]:
        return [
            _text("sku", self.label),
            Fact(key="invoice.line_no", value=str(self.invoice.first.line_no), kind=K.COUNT),
        ]


# --------------------------------------------------------------------------- #
# Matcher
# --------------------------------------------------------------------------- #
class _Matcher:
    def __init__(self, data: MatchInput) -> None:
        self.data = data
        self.tol = data.tolerances
        self.discrepancies: dict[str, Discrepancy] = {}
        self.line_matches: list[LineMatch] = []
        self.suppressions: list[str] = []
        self.lines_failed = 0
        self.currency_mismatch = False

    # -- recording ------------------------------------------------------------
    def add(
        self,
        dtype: DiscrepancyType,
        scope: str,
        facts: Sequence[Fact],
        summary: str,
        line: LineRef | None = None,
    ) -> str:
        """Record a finding. Reaching the same (type, scope) twice records it once."""
        did = discrepancy_id(dtype, scope)
        if did not in self.discrepancies:
            self.discrepancies[did] = Discrepancy(
                id=did, type=dtype, line=line, facts=tuple(facts), summary=summary[:500]
            )
        return did

    def suppress(self, note: str) -> None:
        if note not in self.suppressions:
            self.suppressions.append(note)

    def missing_field(
        self, doc: DocumentType, name: str, line_no: int | None = None, ref: LineRef | None = None
    ) -> str:
        prefix = DOC_KEY[doc] if line_no is None else f"{DOC_KEY[doc]}.line[{line_no}]"
        where = f"{prefix}.{name}"
        return self.add(
            D.MISSING_FIELD,
            f"field:{where}",
            [_text("document", DOC_LABEL[doc]), _text("field", where)],
            f"The {DOC_LABEL[doc]} has no readable value for {where}, so checks that need "
            "it could not run.",
            ref,
        )

    # -- entry point ------------------------------------------------------------
    def run(self) -> MatchResult:
        data = self.data
        for doc_type, error in data.unavailable.items():
            self._processing_failed(doc_type, error)
        self._read_from_image()
        self._prompt_injection()

        inv, po, grn = data.invoice, data.purchase_order, data.goods_receipt
        if inv is None:
            self.suppress("All invoice checks skipped: the invoice is unavailable.")
        else:
            self._invoice_fields(inv)
            if po is not None:
                self._currency(inv, po)
                self._po_reference(inv, po)
            if grn is not None and po is not None:
                self._grn_po_reference(grn, po)
            if grn is None and DocumentType.GOODS_RECEIPT not in data.unavailable:
                self._missing_grn_document(inv)
            self._duplicates(inv)
            self._header_arithmetic(inv)
            self._lines(inv, po, grn)

        if data.unavailable:
            status = MatchStatus.INCOMPLETE
        elif self.discrepancies:
            status = MatchStatus.EXCEPTIONS
        else:
            status = MatchStatus.CLEAN
        return MatchResult(
            status=status,
            tolerances=self.tol,
            line_matches=tuple(self.line_matches),
            discrepancies=tuple(self.discrepancies.values()),
            suppressions=tuple(self.suppressions),
            lines_failed=self.lines_failed,
        )

    # -- header rules -------------------------------------------------------------
    def _processing_failed(self, doc_type: DocumentType, error: ErrorInfo) -> None:
        self.add(
            D.PROCESSING_FAILED,
            f"doc:{doc_type.value}",
            [_text("document", DOC_LABEL[doc_type]), _text("error_code", error.code.value)],
            f"The {DOC_LABEL[doc_type]} could not be processed ({error.code.value}); checks "
            "that need it were skipped.",
        )

    def _prompt_injection(self) -> None:
        documents = {
            DocumentType.PURCHASE_ORDER: self.data.purchase_order,
            DocumentType.INVOICE: self.data.invoice,
            DocumentType.GOODS_RECEIPT: self.data.goods_receipt,
        }
        for doc_type, doc in documents.items():
            rules = sorted(set(self.data.injection_rules.get(doc_type, ())))
            model_flag = doc is not None and doc.flagged_instructions_to_ai
            if not rules and not model_flag:
                continue
            sources = []
            if rules:
                sources.append("the security filter")
            if model_flag:
                sources.append("the extraction model")
            self.add(
                D.SUSPECTED_PROMPT_INJECTION,
                f"doc:{doc_type.value}",
                [
                    _text("document", DOC_LABEL[doc_type]),
                    _text("detector_rules", ", ".join(rules) or "none"),
                    _text("model_flag", "yes" if model_flag else "no"),
                ],
                f"The {DOC_LABEL[doc_type]} contains text addressed to an AI system (flagged by "
                f"{' and '.join(sources)}). It was treated as data and did not affect matching.",
            )

    def _read_from_image(self) -> None:
        """OCR can misread a digit without noticing, so a scan is never a clean match."""
        for doc_type, ocr in self.data.read_from_image.items():
            if doc_type in self.data.unavailable:
                continue  # nothing was extracted; already reported as processing_failed
            label = DOC_LABEL[doc_type]
            self.add(
                D.READ_FROM_IMAGE,
                f"doc:{doc_type.value}",
                [
                    _text("document", label),
                    Fact(key="ocr.pages", value=str(ocr.pages), kind=K.COUNT),
                    Fact(key="ocr.confidence_pct", value=str(ocr.confidence), kind=K.PERCENT),
                    Fact(key="ocr.unsure_words", value=str(ocr.unsure_words), kind=K.COUNT),
                ],
                f"The {label} was read from an image, so digits may be misread. "
                "Compare the values with the original before relying on any finding.",
            )

    def _invoice_fields(self, inv: Invoice) -> None:
        for name in ("vendor_name", "invoice_number", "invoice_date", "currency", "total"):
            if getattr(inv, name) is None:
                self.missing_field(DocumentType.INVOICE, name)

    def _currency(self, inv: Invoice, po: PurchaseOrder) -> None:
        if po.currency is None:
            self.missing_field(DocumentType.PURCHASE_ORDER, "currency")
        if inv.currency is None or po.currency is None or inv.currency == po.currency:
            return
        self.currency_mismatch = True
        self.add(
            D.CURRENCY_MISMATCH,
            "header:currency",
            [
                Fact(key="po.currency", value=po.currency, kind=K.CURRENCY),
                Fact(key="invoice.currency", value=inv.currency, kind=K.CURRENCY),
            ],
            f"The invoice is in {inv.currency} but the purchase order is in {po.currency}.",
        )
        self.suppress("Price checks skipped: the currencies differ and no FX conversion is done.")

    def _po_reference(self, inv: Invoice, po: PurchaseOrder) -> None:
        if po.po_number is None:
            self.missing_field(DocumentType.PURCHASE_ORDER, "po_number")
        elif inv.po_number is None:
            self.missing_field(DocumentType.INVOICE, "po_number")
        elif reference_key(inv.po_number) != reference_key(po.po_number):
            self.add(
                D.PO_NUMBER_MISMATCH,
                "header:invoice.po_number",
                [_text("po.po_number", po.po_number), _text("invoice.po_number", inv.po_number)],
                f"The invoice references purchase order {inv.po_number}, but the purchase "
                f"order provided is {po.po_number}.",
            )

    def _grn_po_reference(self, grn: GoodsReceipt, po: PurchaseOrder) -> None:
        if grn.po_number is None or po.po_number is None:
            return
        if reference_key(grn.po_number) != reference_key(po.po_number):
            self.add(
                D.PO_NUMBER_MISMATCH,
                "header:grn.po_number",
                [_text("po.po_number", po.po_number), _text("grn.po_number", grn.po_number)],
                f"The goods receipt was recorded against {grn.po_number}, but the purchase "
                f"order provided is {po.po_number}.",
            )

    def _missing_grn_document(self, inv: Invoice) -> None:
        self.add(
            D.MISSING_GRN,
            "doc:goods_receipt",
            [_text("invoice.invoice_number", inv.invoice_number or "unknown")],
            "No goods receipt note was provided, so nothing on this invoice is confirmed as "
            "received.",
        )
        self.suppress("Received-quantity checks skipped: no goods receipt was provided.")

    def _duplicates(self, inv: Invoice) -> None:
        if inv.vendor_name is None:
            return
        vkey = vendor_key(inv.vendor_name)
        window = timedelta(days=self.tol.duplicate_window_days)
        for prior in self.data.history:
            if prior.vendor_key != vkey:
                continue
            same_number = (
                inv.invoice_number is not None
                and prior.invoice_number is not None
                and reference_key(inv.invoice_number) == reference_key(prior.invoice_number)
            )
            same_amount = (
                inv.total is not None
                and prior.total is not None
                and abs(inv.total - prior.total) <= self.tol.amount_abs
                and (inv.currency is None or prior.currency in (None, inv.currency))
                and inv.invoice_date is not None
                and prior.invoice_date is not None
                and abs(inv.invoice_date - prior.invoice_date) <= window
            )
            if same_number or same_amount:
                self._duplicate(inv, prior, same_number=same_number)
                return  # one duplicate finding per invoice

    def _duplicate(self, inv: Invoice, prior: InvoiceFingerprint, *, same_number: bool) -> None:
        basis = (
            "same invoice number"
            if same_number
            else f"same total within {self.tol.duplicate_window_days} days"
        )
        prior_no = prior.invoice_number or "unknown"
        facts = [_text("basis", basis), _text("prior.invoice_number", prior_no)]
        if prior.invoice_date is not None:
            facts.append(
                Fact(key="prior.invoice_date", value=prior.invoice_date.isoformat(), kind=K.DATE)
            )
        if prior.total is not None:
            facts.append(Fact(key="prior.total", value=amount(prior.total), kind=K.AMOUNT))
        if inv.total is not None:
            facts.append(Fact(key="invoice.total", value=amount(inv.total), kind=K.AMOUNT))
        self.add(
            D.DUPLICATE_INVOICE,
            "header:duplicate",
            facts,
            f"Possible duplicate: an earlier invoice from this vendor ({prior_no}) matches on "
            f"{basis}.",
        )

    def _header_arithmetic(self, inv: Invoice) -> None:
        tol = self.tol.amount_abs
        if inv.subtotal is not None:
            products = [
                q2(ln.quantity * ln.unit_price)
                for ln in inv.line_items
                if ln.quantity is not None and ln.unit_price is not None
            ]
            computed = sum(products, Decimal(0))
            if len(products) != len(inv.line_items):
                self.suppress("Subtotal check skipped: some invoice lines lack quantity or price.")
            elif abs(computed - inv.subtotal) > tol:
                self.add(
                    D.ARITHMETIC_ERROR,
                    "header:subtotal",
                    [
                        Fact(key="invoice.subtotal", value=amount(inv.subtotal), kind=K.AMOUNT),
                        Fact(key="computed.subtotal", value=amount(computed), kind=K.AMOUNT),
                        Fact(
                            key="difference", value=amount(inv.subtotal - computed), kind=K.AMOUNT
                        ),
                    ],
                    f"The invoice subtotal {amount(inv.subtotal)} does not equal the sum of "
                    f"quantity x unit price over its lines, {amount(computed)}.",
                )
        if inv.subtotal is None or inv.tax_amount is None or inv.total is None:
            self.suppress("Total check skipped: subtotal, tax or total is missing.")
            return
        expected = inv.subtotal + inv.tax_amount
        if abs(expected - inv.total) > tol:
            self.add(
                D.ARITHMETIC_ERROR,
                "header:total",
                [
                    Fact(key="invoice.subtotal", value=amount(inv.subtotal), kind=K.AMOUNT),
                    Fact(key="invoice.tax_amount", value=amount(inv.tax_amount), kind=K.AMOUNT),
                    Fact(key="invoice.total", value=amount(inv.total), kind=K.AMOUNT),
                    Fact(key="computed.total", value=amount(expected), kind=K.AMOUNT),
                    Fact(key="difference", value=amount(inv.total - expected), kind=K.AMOUNT),
                ],
                f"The invoice total {amount(inv.total)} does not equal subtotal plus tax, "
                f"{amount(expected)}.",
            )

    # -- line rules -------------------------------------------------------------
    def _lines(self, inv: Invoice, po: PurchaseOrder | None, grn: GoodsReceipt | None) -> None:
        inv_groups, inv_unkeyed = group_lines(inv.line_items)
        po_groups = group_lines(po.line_items)[0] if po else {}
        grn_groups = group_lines(grn.line_items)[0] if grn else {}
        if po is None:
            self.suppress("Invoice-vs-PO line checks skipped: the purchase order is unavailable.")

        for line in inv_unkeyed:
            ref = LineRef(invoice_line_no=line.line_no)
            self.missing_field(DocumentType.INVOICE, "sku", line.line_no, ref)
        for doc_type, groups in (
            (DocumentType.INVOICE, inv_groups),
            (DocumentType.PURCHASE_ORDER, po_groups),
            (DocumentType.GOODS_RECEIPT, grn_groups),
        ):
            for g in groups.values():
                if len(g.lines) > 1:
                    self._duplicate_line(doc_type, g)

        for key, inv_g in inv_groups.items():
            po_g, grn_g = po_groups.get(key), grn_groups.get(key)
            label = po_g.label if po_g else inv_g.label  # the PO wording is canonical
            item = _Item(
                key=key,
                label=label,
                ref=LineRef(
                    sku=label,
                    po_line_no=po_g.first.line_no if po_g else None,
                    invoice_line_no=inv_g.first.line_no,
                    grn_line_no=grn_g.first.line_no if grn_g else None,
                ),
                invoice=inv_g,
                po=po_g,
                grn=grn_g,
            )
            try:
                self._item(item, po_available=po is not None, grn_available=grn is not None)
            except (ArithmeticError, MatchingError) as exc:
                self._item_failed(item, exc)

    def _item_failed(self, item: _Item, exc: ArithmeticError | MatchingError) -> None:
        err = exc if isinstance(exc, MatchingError) else MatchingError(type(exc).__name__)
        log.exception("matching.item_failed", key=item.key, code=err.code, detail=err.detail)
        self.lines_failed += 1
        did = self.add(
            D.PROCESSING_FAILED,
            f"line:{item.key}",
            [*item.base_facts, _text("error_code", err.code.value)],
            f"Invoice line {item.invoice.first.line_no} could not be checked automatically.",
            item.ref,
        )
        self.line_matches.append(
            LineMatch(
                line=item.ref,
                ordered_qty=None,
                received_qty=None,
                billed_qty=None,
                po_unit_price=None,
                invoice_unit_price=None,
                status=LineMatchStatus.DISCREPANCY,
                discrepancy_ids=(did,),
            )
        )

    def _duplicate_line(self, doc: DocumentType, g: _Group) -> None:
        line_nos = ", ".join(str(ln.line_no) for ln in g.lines)
        facts = [
            _text("document", DOC_LABEL[doc]),
            _text("sku", g.label),
            Fact(key=f"{DOC_KEY[doc]}.line_count", value=str(len(g.lines)), kind=K.COUNT),
            _text(f"{DOC_KEY[doc]}.line_numbers", line_nos),
        ]
        total = g.total_qty
        if total is not None:
            facts.append(
                Fact(key=f"{DOC_KEY[doc]}.total_quantity", value=qty(total), kind=K.QUANTITY)
            )
        self.add(
            D.DUPLICATE_LINE_ITEM,
            f"dup:{DOC_KEY[doc]}:{g.key}",
            facts,
            f"Item {g.label} appears {len(g.lines)} times on the {DOC_LABEL[doc]} (lines "
            f"{line_nos}); the quantities were added together for matching.",
            LineRef(sku=g.label),
        )

    def _item(self, item: _Item, *, po_available: bool, grn_available: bool) -> None:
        ids: list[str] = []
        priced = self._valid_lines(item, ids)
        if priced is None:
            self.suppress(f"Quantity, price and arithmetic checks skipped for item {item.label}.")
        else:
            ids += self._line_arithmetic(item, priced)
        not_on_po = po_available and item.po is None
        if not_on_po:
            ids.append(self._item_not_on_po(item))
        elif item.po is not None and priced is not None:
            ids += self._price(item, item.po, priced)
        if priced is not None:
            ids += self._quantity(item, grn_available=grn_available)

        if not_on_po:
            status = LineMatchStatus.UNMATCHED
        else:
            status = LineMatchStatus.DISCREPANCY if ids else LineMatchStatus.MATCHED
        self.line_matches.append(
            LineMatch(
                line=item.ref,
                ordered_qty=item.po.total_qty if item.po else None,
                received_qty=item.grn.total_qty if item.grn else None,
                billed_qty=item.invoice.total_qty,
                po_unit_price=item.po.first.unit_price if item.po else None,
                invoice_unit_price=item.invoice.first.unit_price,
                status=status,
                discrepancy_ids=tuple(dict.fromkeys(ids)),
            )
        )

    def _valid_lines(self, item: _Item, ids: list[str]) -> list[_Priced] | None:
        """The item's invoice lines, or ``None`` if any quantity or price is unusable."""
        priced: list[_Priced] = []
        for ln in item.invoice.lines:
            if ln.quantity is None:
                ids.append(
                    self.missing_field(DocumentType.INVOICE, "quantity", ln.line_no, item.ref)
                )
            elif ln.quantity <= 0:
                ids.append(self._invalid_quantity(item, ln.line_no, ln.quantity))
            if ln.unit_price is None:
                ids.append(
                    self.missing_field(DocumentType.INVOICE, "unit_price", ln.line_no, item.ref)
                )
            if ln.quantity is not None and ln.quantity > 0 and ln.unit_price is not None:
                priced.append(_Priced(ln.line_no, ln.quantity, ln.unit_price, ln.line_total))
        return priced if len(priced) == len(item.invoice.lines) else None

    def _invalid_quantity(self, item: _Item, line_no: int, quantity: Decimal) -> str:
        return self.add(
            D.INVALID_QUANTITY,
            f"qty:invoice:{item.key}:{line_no}",
            [*item.base_facts, Fact(key="invoice.quantity", value=qty(quantity), kind=K.QUANTITY)],
            f"Invoice line {line_no} bills a quantity of {qty(quantity)}, which is not a valid "
            "quantity.",
            item.ref,
        )

    def _line_arithmetic(self, item: _Item, priced: list[_Priced]) -> list[str]:
        ids = []
        for ln in priced:
            expected = q2(ln.quantity * ln.unit_price)
            if ln.line_total is None or abs(ln.line_total - expected) <= self.tol.amount_abs:
                continue
            facts = [
                *item.base_facts,
                Fact(key="invoice.quantity", value=qty(ln.quantity), kind=K.QUANTITY),
                Fact(key="invoice.unit_price", value=amount(ln.unit_price), kind=K.AMOUNT),
                Fact(key="invoice.line_total", value=amount(ln.line_total), kind=K.AMOUNT),
                Fact(key="computed.line_total", value=amount(expected), kind=K.AMOUNT),
                Fact(key="difference", value=amount(ln.line_total - expected), kind=K.AMOUNT),
            ]
            summary = (
                f"Invoice line {ln.line_no} shows {amount(ln.line_total)}, but "
                f"{qty(ln.quantity)} x {amount(ln.unit_price)} = {amount(expected)}."
            )
            scope = f"line_total:{item.key}:{ln.line_no}"
            ids.append(self.add(D.ARITHMETIC_ERROR, scope, facts, summary, item.ref))
        return ids

    def _item_not_on_po(self, item: _Item) -> str:
        facts = list(item.base_facts)
        billed = item.invoice.total_qty
        if billed is not None:
            facts.append(Fact(key="invoice.quantity", value=qty(billed), kind=K.QUANTITY))
        return self.add(
            D.ITEM_NOT_ON_PO,
            f"line:{item.key}",
            facts,
            f"Item {item.label} is billed on the invoice but is not on the purchase order.",
            item.ref,
        )

    def _price(self, item: _Item, po: _Group, priced: list[_Priced]) -> list[str]:
        po_price = po.first.unit_price
        if po_price is None:
            doc = DocumentType.PURCHASE_ORDER
            return [self.missing_field(doc, "unit_price", po.first.line_no, item.ref)]
        if self.currency_mismatch:
            return []
        # With repeated lines, judge the price furthest from the PO price.
        price = max((ln.unit_price for ln in priced), key=lambda p: abs(p - po_price))
        facts = [
            *item.base_facts,
            Fact(key="po.unit_price", value=amount(po_price), kind=K.AMOUNT),
            Fact(key="invoice.unit_price", value=amount(price), kind=K.AMOUNT),
            Fact(key="tolerance_pct", value=pct(self.tol.price_pct), kind=K.PERCENT),
        ]
        if po_price <= 0:
            if price == po_price:
                return []
            summary = (
                f"Item {item.label} is priced {amount(price)} on the invoice but "
                f"{amount(po_price)} on the purchase order."
            )
        else:
            variance = abs(price - po_price) / po_price * 100
            if variance <= self.tol.price_pct:
                return []
            direction = "above" if price > po_price else "below"
            facts += [
                Fact(key="variance_pct", value=pct(variance), kind=K.PERCENT),
                Fact(key="difference_per_unit", value=amount(price - po_price), kind=K.AMOUNT),
            ]
            summary = (
                f"Item {item.label} is invoiced at {amount(price)} per unit, {pct(variance)}% "
                f"{direction} the PO price of {amount(po_price)} (tolerance "
                f"{pct(self.tol.price_pct)}%)."
            )
        return [self.add(D.PRICE_VARIANCE, f"line:{item.key}", facts, summary, item.ref)]

    def _quantity(self, item: _Item, *, grn_available: bool) -> list[str]:
        billed = item.invoice.total_qty
        if billed is None:  # pragma: no cover - _valid_lines guarantees quantities
            return []
        ids: list[str] = []
        received: Decimal | None = None
        if grn_available and item.grn is None:
            summary = f"Item {item.label} is invoiced but the goods receipt has no line for it."
            ids.append(
                self.add(D.MISSING_GRN, f"line:{item.key}", item.base_facts, summary, item.ref)
            )
        elif item.grn is not None:
            received = item.grn.total_qty
            if received is None:
                doc, line_no = DocumentType.GOODS_RECEIPT, item.grn.first.line_no
                ids.append(self.missing_field(doc, "quantity", line_no, item.ref))
        ordered = item.po.total_qty if item.po else None

        tol = self.tol.quantity_abs
        over_received = received is not None and billed - received > tol
        over_ordered = ordered is not None and billed - ordered > tol
        if not (over_received or over_ordered):
            return ids
        facts = [*item.base_facts, Fact(key="invoice.quantity", value=qty(billed), kind=K.QUANTITY)]
        reasons = []
        if received is not None:
            facts.append(Fact(key="grn.quantity_received", value=qty(received), kind=K.QUANTITY))
            if over_received:
                reasons.append(f"only {qty(received)} were received")
                excess = qty(billed - received)
                facts.append(Fact(key="excess_over_received", value=excess, kind=K.QUANTITY))
        if ordered is not None:
            facts.append(Fact(key="po.quantity_ordered", value=qty(ordered), kind=K.QUANTITY))
            if over_ordered:
                reasons.append(f"only {qty(ordered)} were ordered")
                excess = qty(billed - ordered)
                facts.append(Fact(key="excess_over_ordered", value=excess, kind=K.QUANTITY))
        summary = (
            f"The invoice bills {qty(billed)} of item {item.label}, but {' and '.join(reasons)}."
        )
        ids.append(self.add(D.QUANTITY_VARIANCE, f"line:{item.key}", facts, summary, item.ref))
        return ids


def match_documents(data: MatchInput) -> MatchResult:
    """Apply every rule and return the complete, deterministic match result."""
    return _Matcher(data).run()
