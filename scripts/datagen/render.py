"""Render drafts to PDF with reportlab.

Layouts differ on purpose (column order, labels, language, number and date
formats, where the SKU sits) so extraction is not trivially easy:

* PO / GRN: the buyer's ERP layouts (one each).
* Invoices: ``classic`` (gridded table), ``modern`` (banded header, SKU under the
  description, quantity and unit merged), ``gst`` (Indian tax invoice: HSN column,
  CGST/SGST split, lakh grouping) and ``european`` (German labels, decimal comma).

Output is byte-reproducible: reportlab's ``invariant`` mode fixes timestamps and IDs.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from io import BytesIO
from typing import Any

from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    Flowable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from datagen.catalog import BUYER, Vendor
from datagen.formatting import (
    DateStyle,
    NumberStyle,
    fmt_amount,
    fmt_date,
    fmt_percent,
    fmt_qty,
    q2,
)
from datagen.scenarios import Draft, DraftLine

rl_config.invariant = 1  # deterministic bytes (no creation date / random document ID)

SYNTHETIC_FOOTER = (
    "Synthetic document generated for the Tally Reconciliation demo. Not a real transaction."
)

HEADER_BG = colors.HexColor("#E8E8E8")
_SS = getSampleStyleSheet()
BODY = ParagraphStyle(
    "body", parent=_SS["BodyText"], fontName="Helvetica", fontSize=8.5, leading=11
)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7, leading=9, textColor=colors.grey)
BOLD = ParagraphStyle("bold", parent=BODY, fontName="Helvetica-Bold")
TITLE = ParagraphStyle("title", parent=BODY, fontName="Helvetica-Bold", fontSize=16, leading=20)
TITLE_C = ParagraphStyle("title_c", parent=TITLE, alignment=TA_CENTER)
RIGHT = ParagraphStyle("right", parent=BODY, alignment=TA_RIGHT)
HIDDEN = ParagraphStyle("hidden", parent=BODY, fontSize=1, leading=1.2, textColor=colors.white)
WHITE_TITLE = ParagraphStyle(
    "white_title", parent=TITLE, textColor=colors.white, fontSize=18, leading=22
)


@dataclass(frozen=True)
class Rendered:
    pdf: bytes
    pages: int
    template: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.pdf).hexdigest()


def _footer(canvas: Canvas, doc: Any) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 6.5)
    canvas.setFillColor(colors.grey)
    canvas.drawString(15 * mm, 8 * mm, SYNTHETIC_FOOTER)
    canvas.drawRightString(A4[0] - 15 * mm, 8 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _build(story: list[Flowable], title: str, template: str) -> Rendered:
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm,
        bottomMargin=16 * mm, title=title, author="synthetic", creator="tally-recon datagen",
        invariant=1,
    )  # fmt: skip
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return Rendered(pdf=buf.getvalue(), pages=doc.page, template=template)


def _p(text: str, style: ParagraphStyle = BODY) -> Paragraph:
    escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(escaped.replace("\n", "<br/>"), style)


def _grid_table(rows: Sequence[Sequence[object]], widths: Sequence[float], *,
                right_cols: Sequence[int] = (), header_bg: Any = HEADER_BG,
                grid: bool = True) -> Table:  # fmt: skip
    table = Table([list(r) for r in rows], colWidths=list(widths), repeatRows=1)
    style: list[tuple[Any, ...]] = [
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]
    style += [("ALIGN", (c, 0), (c, -1), "RIGHT") for c in right_cols]
    if grid:
        style.append(("GRID", (0, 0), (-1, -1), 0.4, colors.grey))
    else:
        style.append(("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#CCCCCC")))
    table.setStyle(TableStyle(style))
    return table


def _kv_table(
    pairs: Sequence[tuple[str, str]], widths: tuple[float, float] = (32 * mm, 50 * mm)
) -> Table:
    t = Table([[_p(k, BOLD), _p(v)] for k, v in pairs], colWidths=list(widths))
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                           ("TOPPADDING", (0, 0), (-1, -1), 1)]))  # fmt: skip
    return t


def _totals(rows: Sequence[tuple[str, str]], bold_last: bool = True) -> Table:
    t = Table([[_p(k, BOLD), _p(v, RIGHT)] for k, v in rows], colWidths=[45 * mm, 35 * mm],
              hAlign="RIGHT")  # fmt: skip
    style: list[tuple[Any, ...]] = [("LINEABOVE", (0, 0), (-1, 0), 0.5, colors.grey)]
    if bold_last:
        style.append(("LINEABOVE", (0, -1), (-1, -1), 1, colors.black))
    t.setStyle(TableStyle(style))
    return t


def _two_col(left: Flowable | list[Flowable], right: Flowable | list[Flowable]) -> Table:
    t = Table([[left, right]], colWidths=[95 * mm, 85 * mm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def _notes(draft: Draft, heading: str) -> list[Flowable]:
    out: list[Flowable] = []
    if draft.notes:
        out += [Spacer(1, 4 * mm), _p(heading, BOLD)]
        out += [_p(n) for n in draft.notes]
    out += [_p(h, HIDDEN) for h in draft.hidden_notes]
    return out


def _bank(vendor: Vendor, heading: str) -> list[Flowable]:
    return [Spacer(1, 4 * mm), _p(heading, BOLD), _p("\n".join(vendor.bank.lines))]


# --------------------------------------------------------------------------- #
# Printed-value helpers shared with ground truth
# --------------------------------------------------------------------------- #
_GERMAN_UOM = {
    "pcs": "Stk", "box": "Karton", "set": "Satz", "roll": "Rolle", "kg": "kg", "m": "m",
    "pair": "Paar", "coil": "Ring", "bottle": "Flasche", "pack": "Pack", "can": "Kanister",
    "ream": "Pack",
}  # fmt: skip


def printed_invoice_uom(template: str, uom: str) -> str:
    return _GERMAN_UOM.get(uom, uom) if template == "european" else uom


def _hsn(sku: str) -> str:
    digits = int("".join(ch for ch in sku if ch.isdigit()) or "0")
    return f"{8400 + (digits * 7919) % 1500:04d}"


# --------------------------------------------------------------------------- #
# Purchase order and GRN (buyer's ERP)
# --------------------------------------------------------------------------- #
PO_NUMBERS = NumberStyle.WESTERN
PO_DATES = DateStyle.DMY_SLASH
GRN_DATES = DateStyle.ISO


def _po_amt(value: Decimal) -> str:
    return fmt_amount(value, PO_NUMBERS)


def render_po(draft: Draft) -> Rendered:
    amt = _po_amt
    v, cur = draft.vendor, draft.vendor.currency
    header = _two_col(
        [_p(BUYER.name, BOLD), _p("\n".join(BUYER.address)), _p(f"GSTIN: {BUYER.tax_id}")],
        [_p("PURCHASE ORDER", TITLE),
         _kv_table([("PO Number", draft.po_number), ("PO Date", fmt_date(draft.po_date, PO_DATES)),
                    ("Currency", cur), ("Payment Terms", "Net 30")])],
    )  # fmt: skip
    vendor_block = [_p("Supplier", BOLD), _p(v.name), _p("\n".join(v.address)),
                    _p(f"{v.tax_id_label}: {v.tax_id}")]  # fmt: skip
    rows: list[list[object]] = [
        ["#", "Item Code", "Description", "Qty", "UoM", "Unit Price", "Amount"]
    ]
    for i, ln in enumerate(draft.po_lines, 1):
        rows.append([str(i), ln.item.sku, _p(ln.item.description), fmt_qty(ln.qty, PO_NUMBERS),
                     ln.item.uom, amt(ln.unit_price), amt(ln.computed_total)])  # fmt: skip
    table = _grid_table(rows, [8 * mm, 22 * mm, 66 * mm, 15 * mm, 13 * mm, 25 * mm, 31 * mm],
                        right_cols=(3, 5, 6))  # fmt: skip
    totals = _totals([
        ("Subtotal", amt(draft.po_subtotal)),
        (f"{v.tax_label} @ {fmt_percent(v.tax_rate, PO_NUMBERS)}%", amt(draft.po_tax)),
        (f"Total ({cur})", amt(draft.po_total)),
    ])  # fmt: skip
    terms = _p("Deliver to: Receiving Bay 3, Harborview Assembly, Pune. Quote the PO number on "
               "all invoices and delivery notes.", SMALL)  # fmt: skip
    story = [header, Spacer(1, 5 * mm), *vendor_block, Spacer(1, 5 * mm), table,
             Spacer(1, 3 * mm), totals, Spacer(1, 6 * mm), terms]  # fmt: skip
    return _build(story, f"Purchase Order {draft.po_number}", "po_standard")


def render_grn(draft: Draft) -> Rendered:
    if draft.grn_lines is None:
        raise ValueError(f"{draft.set_id}: no GRN to render")
    header = _two_col(
        [_p(BUYER.name, BOLD), _p("Stores & Receiving"), _p("\n".join(BUYER.address))],
        [_p("GOODS RECEIVED NOTE", TITLE),
         _kv_table([("GRN No.", draft.grn_number),
                    ("Date Received", fmt_date(draft.received_date, GRN_DATES)),
                    ("PO Reference", draft.grn_po_ref),
                    ("Supplier", draft.vendor.name)])],
    )  # fmt: skip
    rows: list[list[object]] = [["#", "Item Code", "Description", "UoM", "Qty Ordered",
                                 "Qty Received", "Remarks"]]  # fmt: skip
    for i, g in enumerate(draft.grn_lines, 1):
        if g.ordered is None:
            remark = "Not on PO"
        elif g.received < g.ordered:
            remark = "Short"
        else:
            remark = "OK"
        rows.append([str(i), g.item.sku, _p(g.item.description), g.item.uom,
                     "-" if g.ordered is None else fmt_qty(g.ordered, PO_NUMBERS),
                     fmt_qty(g.received, PO_NUMBERS), remark])  # fmt: skip
    table = _grid_table(rows, [8 * mm, 22 * mm, 70 * mm, 13 * mm, 22 * mm, 23 * mm, 22 * mm],
                        right_cols=(4, 5))  # fmt: skip
    sign = _kv_table([("Received by", "Stores Officer"), ("Inspected", "Visual / count check")])
    return _build([header, Spacer(1, 6 * mm), table, Spacer(1, 8 * mm), sign],
                  f"GRN {draft.grn_number}", "grn_standard")  # fmt: skip


# --------------------------------------------------------------------------- #
# Invoice templates
# --------------------------------------------------------------------------- #
def _inv_common(draft: Draft) -> tuple[Vendor, str, NumberStyle, Callable[[Any], str]]:
    v = draft.vendor
    style = v.number_style
    return v, draft.invoice_currency, style, (lambda x: fmt_amount(x, style))


def _invoice_classic(draft: Draft) -> list[Flowable]:
    v, cur, ns, amt = _inv_common(draft)
    title = "TAX INVOICE" if v.country in {"IN", "GB"} else "INVOICE"
    header = _two_col(
        [_p(v.name, BOLD), _p("\n".join(v.address)), _p(f"{v.tax_id_label}: {v.tax_id}")],
        [_p(title, TITLE),
         _kv_table([("Invoice No.", draft.invoice_number),
                    ("Invoice Date", fmt_date(draft.invoice_date, v.date_style)),
                    ("PO Reference", draft.invoice_po_ref), ("Currency", cur)])],
    )  # fmt: skip
    bill_to = [_p("Bill To", BOLD), _p(BUYER.name), _p("\n".join(BUYER.address))]
    rows: list[list[object]] = [
        ["#", "Item Code", "Description", "Qty", "UoM", "Unit Price", "Amount"]
    ]
    for i, ln in enumerate(draft.invoice_lines, 1):
        rows.append([str(i), ln.sku_printed, _p(ln.item.description), fmt_qty(ln.qty, ns),
                     ln.item.uom, amt(ln.unit_price), amt(ln.printed_total)])  # fmt: skip
    table = _grid_table(rows, [8 * mm, 22 * mm, 66 * mm, 15 * mm, 13 * mm, 25 * mm, 31 * mm],
                        right_cols=(3, 5, 6))  # fmt: skip
    totals = _totals([
        ("Subtotal", amt(draft.invoice_subtotal)),
        (f"{v.tax_label} @ {fmt_percent(v.tax_rate, ns)}%", amt(draft.invoice_tax)),
        (f"Total Due ({cur})", amt(draft.invoice_total)),
    ])  # fmt: skip
    return [header, Spacer(1, 5 * mm), *bill_to, Spacer(1, 5 * mm), table, Spacer(1, 3 * mm),
            totals, *_notes(draft, "Notes"), *_bank(v, "Remit To")]  # fmt: skip


def _invoice_modern(draft: Draft) -> list[Flowable]:
    v, cur, ns, amt = _inv_common(draft)
    band = Table([[_p(v.name, WHITE_TITLE), _p("Invoice", WHITE_TITLE)]],
                 colWidths=[120 * mm, 60 * mm])  # fmt: skip
    band.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#1F3A5F")),
                              ("ALIGN", (1, 0), (1, 0), "RIGHT"),
                              ("TOPPADDING", (0, 0), (-1, -1), 8),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))  # fmt: skip
    meta = _two_col(
        [_p("BILLED TO", SMALL), _p(BUYER.name, BOLD), _p("\n".join(BUYER.address))],
        [_kv_table([("INVOICE #", draft.invoice_number),
                    ("DATE ISSUED", fmt_date(draft.invoice_date, v.date_style)),
                    ("PURCHASE ORDER", draft.invoice_po_ref),
                    (v.tax_id_label, v.tax_id)], widths=(35 * mm, 45 * mm))],
    )  # fmt: skip
    rows: list[list[object]] = [["Item", "Qty", "Rate", "Amount"]]
    for ln in draft.invoice_lines:
        item_cell = [_p(ln.item.description), _p(f"SKU {ln.sku_printed}", SMALL)]
        rows.append([item_cell, f"{fmt_qty(ln.qty, ns)} {ln.item.uom}", amt(ln.unit_price),
                     amt(ln.printed_total)])  # fmt: skip
    table = _grid_table(rows, [100 * mm, 25 * mm, 25 * mm, 30 * mm], right_cols=(1, 2, 3),
                        header_bg=colors.HexColor("#DCE6F2"), grid=False)  # fmt: skip
    totals = _totals([
        ("Subtotal", amt(draft.invoice_subtotal)),
        (f"Tax ({fmt_percent(v.tax_rate, ns)}%)", amt(draft.invoice_tax)),
        ("Amount Due", f"{cur} {amt(draft.invoice_total)}"),
    ])  # fmt: skip
    return [band, Spacer(1, 5 * mm), meta, Spacer(1, 6 * mm), table, Spacer(1, 3 * mm), totals,
            *_notes(draft, "Notes"), *_bank(v, "Payment details"),
            _p(f"Address: {', '.join(v.address)}", SMALL)]  # fmt: skip


def _invoice_gst(draft: Draft) -> list[Flowable]:
    v, cur, ns, amt = _inv_common(draft)
    half = v.tax_rate / 2
    cgst = q2(draft.invoice_tax / 2)
    sgst = draft.invoice_tax - cgst
    head = [_p("TAX INVOICE", TITLE_C), _p("(Original for Recipient)", SMALL), Spacer(1, 2 * mm),
            _p(v.name, BOLD), _p(", ".join(v.address)), _p(f"GSTIN/UIN: {v.tax_id}")]  # fmt: skip
    meta = Table(
        [[_p("Invoice No.", BOLD), _p(draft.invoice_number), _p("Dated", BOLD),
          _p(fmt_date(draft.invoice_date, v.date_style))],
         [_p("Buyer's Order No.", BOLD), _p(draft.invoice_po_ref), _p("Order Dated", BOLD),
          _p(fmt_date(draft.po_date, v.date_style))],
         [_p("Place of Supply", BOLD), _p("Maharashtra (27)"), _p("Currency", BOLD), _p(cur)]],
        colWidths=[35 * mm, 55 * mm, 30 * mm, 60 * mm],
    )  # fmt: skip
    meta.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey)]))
    buyer = [_p("Buyer (Bill to)", BOLD), _p(BUYER.name), _p(", ".join(BUYER.address)),
             _p(f"GSTIN/UIN: {BUYER.tax_id}")]  # fmt: skip
    rows: list[list[object]] = [["Sl", "Description of Goods", "Part No.", "HSN/SAC", "Qty",
                                 "Unit", "Rate", "Amount"]]  # fmt: skip
    for i, ln in enumerate(draft.invoice_lines, 1):
        rows.append([str(i), _p(ln.item.description), ln.sku_printed, _hsn(ln.item.sku),
                     fmt_qty(ln.qty, ns), ln.item.uom, amt(ln.unit_price),
                     amt(ln.printed_total)])  # fmt: skip
    widths = [8 * mm, 58 * mm, 22 * mm, 16 * mm, 14 * mm, 12 * mm, 22 * mm, 28 * mm]
    table = _grid_table(rows, widths, right_cols=(4, 6, 7))
    totals = _totals([
        ("Taxable Value", amt(draft.invoice_subtotal)),
        (f"CGST @ {fmt_percent(half, ns)}%", amt(cgst)),
        (f"SGST @ {fmt_percent(half, ns)}%", amt(sgst)),
        ("Total GST", amt(draft.invoice_tax)),
        (f"Grand Total ({cur})", amt(draft.invoice_total)),
    ])  # fmt: skip
    decl = _p("Declaration: We declare that this invoice shows the actual price of the goods "
              "described and that all particulars are true and correct.", SMALL)  # fmt: skip
    return [*head, Spacer(1, 3 * mm), meta, Spacer(1, 3 * mm), *buyer, Spacer(1, 4 * mm), table,
            Spacer(1, 3 * mm), totals, *_notes(draft, "Remarks"),
            *_bank(v, "Company's Bank Details"), Spacer(1, 3 * mm), decl]  # fmt: skip


def _invoice_european(draft: Draft) -> list[Flowable]:
    v, cur, ns, amt = _inv_common(draft)
    header = _two_col(
        [_p(v.name, BOLD), _p("\n".join(v.address)), _p(f"{v.tax_id_label}: {v.tax_id}")],
        [_p("RECHNUNG", TITLE),
         _kv_table([("Rechnungsnummer", draft.invoice_number),
                    ("Rechnungsdatum", fmt_date(draft.invoice_date, v.date_style)),
                    ("Bestellnummer", draft.invoice_po_ref),
                    ("Lieferdatum", fmt_date(draft.received_date, v.date_style)),
                    ("Währung", cur)], widths=(35 * mm, 47 * mm))],
    )  # fmt: skip
    recipient = [_p("Rechnungsempfänger", BOLD), _p(BUYER.name), _p("\n".join(BUYER.address))]
    rows: list[list[object]] = [["Pos.", "Artikelnr.", "Bezeichnung", "Menge", "Einheit",
                                 "Einzelpreis", "Gesamtpreis"]]  # fmt: skip
    for i, ln in enumerate(draft.invoice_lines, 1):
        rows.append([str(i), ln.sku_printed, _p(ln.item.description), fmt_qty(ln.qty, ns),
                     printed_invoice_uom("european", ln.item.uom), amt(ln.unit_price),
                     amt(ln.printed_total)])  # fmt: skip
    table = _grid_table(rows, [10 * mm, 22 * mm, 64 * mm, 15 * mm, 16 * mm, 24 * mm, 29 * mm],
                        right_cols=(3, 5, 6))  # fmt: skip
    totals = _totals([
        ("Nettobetrag", amt(draft.invoice_subtotal)),
        (f"{v.tax_label} {fmt_percent(v.tax_rate, ns)} %", amt(draft.invoice_tax)),
        (f"Gesamtbetrag ({cur})", amt(draft.invoice_total)),
    ])  # fmt: skip
    terms = _p("Zahlbar innerhalb von 30 Tagen ohne Abzug.", SMALL)
    return [header, Spacer(1, 5 * mm), *recipient, Spacer(1, 5 * mm), table, Spacer(1, 3 * mm),
            totals, *_notes(draft, "Hinweise"), *_bank(v, "Bankverbindung"),
            Spacer(1, 3 * mm), terms]  # fmt: skip


INVOICE_TEMPLATES: dict[str, Callable[[Draft], list[Flowable]]] = {
    "classic": _invoice_classic,
    "modern": _invoice_modern,
    "gst": _invoice_gst,
    "european": _invoice_european,
}


_TERMS = (
    "Terms and Conditions of Sale",
    [
        "1. Prices are as quoted and exclude freight unless stated otherwise on the order.",
        "2. Title passes on full payment. Risk passes on delivery to the buyer's site.",
        "3. Shortages or damage must be reported within 7 days, quoting the delivery note.",
        "4. Interest may be charged on overdue amounts at the statutory rate.",
        "5. Returns are accepted only with prior written authorisation and in original packaging.",
        "6. Warranty claims are limited to repair or replacement of defective goods.",
        "7. Neither party is liable for delays caused by events beyond its reasonable control.",
        "8. These terms are governed by the laws of the seller's place of business.",
    ],
)


def _terms_page() -> list[Flowable]:
    heading, clauses = _TERMS
    return [PageBreak(), _p(heading, TITLE), Spacer(1, 4 * mm),
            *[_p(c) for c in clauses]]  # fmt: skip


def render_invoice(draft: Draft) -> Rendered:
    template = draft.vendor.invoice_template
    story = INVOICE_TEMPLATES[template](draft)
    if draft.terms_page:
        story += _terms_page()
    return _build(story, f"Invoice {draft.invoice_number}", f"invoice_{template}")


def invoice_line_printed_uom(draft: Draft, line: DraftLine) -> str:
    return printed_invoice_uom(draft.vendor.invoice_template, line.item.uom)
