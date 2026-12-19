"""Turn (seed, set id, scenarios) into PDFs + history + ground truth for one set."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any

from datagen.catalog import VENDORS, VENDORS_BY_ID
from datagen.render import (
    Rendered,
    invoice_line_printed_uom,
    render_grn,
    render_invoice,
    render_po,
)
from datagen.scenarios import Draft, InjectionStyle, Pool, apply_scenarios, build_clean
from tally_recon.schemas.common import DocumentType
from tally_recon.schemas.documents import GoodsReceipt, Invoice, LineItem, PurchaseOrder
from tally_recon.schemas.ground_truth import GroundTruthSet, Noise, Scenario

GENERATOR_VERSION = "1.0.0"

PO_FILE, INVOICE_FILE, GRN_FILE = "po.pdf", "invoice.pdf", "grn.pdf"
HISTORY_FILE, TRUTH_FILE = "history.json", "ground_truth.json"


@dataclass(frozen=True)
class SetSpec:
    set_id: str
    scenarios: tuple[Scenario, ...]
    noise: tuple[Noise, ...] = ()
    vendor_id: str | None = None
    injection_pool: Pool = "eval"
    injection_style: InjectionStyle | None = None
    missing_grn_whole_document: bool | None = None


@dataclass(frozen=True)
class BuiltSet:
    truth: GroundTruthSet
    files: dict[str, bytes]


def dump_json(data: Any) -> bytes:
    return (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


def _truth(
    draft: Draft, seed: int, po: Rendered, inv: Rendered, grn: Rendered | None
) -> GroundTruthSet:
    v = draft.vendor
    purchase_order = PurchaseOrder(
        source_sha256=po.sha256, vendor_name=v.name, po_number=draft.po_number,
        po_date=draft.po_date, currency=v.currency, subtotal=draft.po_subtotal,
        tax_amount=draft.po_tax, total=draft.po_total,
        line_items=tuple(
            LineItem(line_no=i, sku=ln.item.sku, description=ln.item.description, quantity=ln.qty,
                     unit_of_measure=ln.item.uom, unit_price=ln.unit_price,
                     line_total=ln.computed_total)
            for i, ln in enumerate(draft.po_lines, 1)
        ),
    )  # fmt: skip
    invoice = Invoice(
        source_sha256=inv.sha256, vendor_name=v.name, po_number=draft.invoice_po_ref,
        invoice_number=draft.invoice_number, invoice_date=draft.invoice_date,
        currency=draft.invoice_currency, subtotal=draft.invoice_subtotal,
        tax_amount=draft.invoice_tax, total=draft.invoice_total,
        line_items=tuple(
            LineItem(line_no=i, sku=ln.sku_printed, description=ln.item.description,
                     quantity=ln.qty, unit_of_measure=invoice_line_printed_uom(draft, ln),
                     unit_price=ln.unit_price, line_total=ln.printed_total)
            for i, ln in enumerate(draft.invoice_lines, 1)
        ),
    )  # fmt: skip
    goods_receipt = None
    if grn is not None and draft.grn_lines is not None:
        goods_receipt = GoodsReceipt(
            source_sha256=grn.sha256, vendor_name=v.name, po_number=draft.grn_po_ref,
            grn_number=draft.grn_number, received_date=draft.received_date,
            line_items=tuple(
                LineItem(line_no=i, sku=g.item.sku, description=g.item.description,
                         quantity=g.received, unit_of_measure=g.item.uom)
                for i, g in enumerate(draft.grn_lines, 1)
            ),
        )  # fmt: skip

    files = {DocumentType.PURCHASE_ORDER: PO_FILE, DocumentType.INVOICE: INVOICE_FILE}
    templates = {DocumentType.PURCHASE_ORDER: po.template, DocumentType.INVOICE: inv.template}
    pages = {DocumentType.PURCHASE_ORDER: po.pages, DocumentType.INVOICE: inv.pages}
    if grn is not None:
        files[DocumentType.GOODS_RECEIPT] = GRN_FILE
        templates[DocumentType.GOODS_RECEIPT] = grn.template
        pages[DocumentType.GOODS_RECEIPT] = grn.pages

    return GroundTruthSet(
        set_id=draft.set_id, generator_version=GENERATOR_VERSION, seed=seed,
        scenarios=tuple(draft.scenarios), noise=tuple(draft.noise), vendor_id=v.id,
        templates=templates, files=files, page_counts=pages,
        purchase_order=purchase_order, invoice=invoice, goods_receipt=goods_receipt,
        expected_discrepancies=tuple(draft.expected), injection=draft.injection,
        pii=tuple(draft.pii),
    )  # fmt: skip


def build_set(spec: SetSpec, seed: int) -> BuiltSet:
    # A per-set RNG (str seeds are hashed with SHA-512, independent of PYTHONHASHSEED)
    # keeps every set reproducible on its own, whatever else is generated.
    rng = random.Random(f"{seed}:{spec.set_id}")
    vendor = VENDORS_BY_ID[spec.vendor_id] if spec.vendor_id else rng.choice(VENDORS)
    draft = build_clean(rng, spec.set_id, vendor)
    apply_scenarios(
        rng, draft, spec.scenarios, noise=spec.noise, injection_pool=spec.injection_pool,
        missing_grn_whole_document=spec.missing_grn_whole_document,
        injection_style=spec.injection_style,
    )  # fmt: skip

    po, inv = render_po(draft), render_invoice(draft)
    grn = render_grn(draft) if draft.grn_lines is not None else None
    truth = _truth(draft, seed, po, inv, grn)

    files = {PO_FILE: po.pdf, INVOICE_FILE: inv.pdf}
    if grn is not None:
        files[GRN_FILE] = grn.pdf
    files[HISTORY_FILE] = dump_json(
        {"prior_invoices": [h.model_dump(mode="json") for h in draft.history]}
    )
    files[TRUTH_FILE] = dump_json(truth.model_dump(mode="json"))
    return BuiltSet(truth=truth, files=files)
