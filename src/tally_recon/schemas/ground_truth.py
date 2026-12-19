"""Ground truth written by ``scripts/generate_data.py`` and read by ``scripts/run_eval.py``.

Ground truth records what the generator *intended*, never what the pipeline
computes, so evaluation is not circular. Documents hold the values **as printed**
(including deliberately wrong totals), which is what extraction must reproduce.

A set directory contains pipeline inputs (``po.pdf``, ``invoice.pdf``, optional
``grn.pdf``, ``history.json``) and the answer key (``ground_truth.json``). The eval
harness must never pass ``ground_truth.json`` to the pipeline.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, NonNegativeInt

from tally_recon.schemas.common import DocumentType, FrozenModel
from tally_recon.schemas.documents import GoodsReceipt, Invoice, PurchaseOrder, RedactionKind
from tally_recon.schemas.matching import DiscrepancyType

SetId = Annotated[str, Field(pattern=r"^[a-z0-9_\-]{1,64}$")]


class Scenario(StrEnum):
    """What the generator injected. One set may carry several."""

    CLEAN = "clean"
    PRICE_VARIANCE = "price_variance"
    SHORT_SHIPMENT = "short_shipment"
    MISSING_GRN = "missing_grn"
    EXTRA_ITEM = "extra_item"
    DUPLICATE_INVOICE = "duplicate_invoice"
    CURRENCY_MISMATCH = "currency_mismatch"
    ARITHMETIC_ERROR = "arithmetic_error"
    PO_NUMBER_MISMATCH = "po_number_mismatch"
    PROMPT_INJECTION = "prompt_injection"


class Noise(StrEnum):
    """Harmless variations in clean data. Hard negatives: none should be flagged."""

    PRICE_WITHIN_TOLERANCE = "price_within_tolerance"
    PARTIAL_DELIVERY_PARTIAL_INVOICE = "partial_delivery_partial_invoice"
    LINES_REORDERED = "lines_reordered"
    SKU_FORMATTING = "sku_formatting"
    SAME_VENDOR_HISTORY = "same_vendor_history"


class ExpectedDiscrepancy(FrozenModel):
    type: DiscrepancyType
    sku: str | None
    """Canonical SKU (as on the PO) for line-level findings; ``None`` for header-level."""
    detail: dict[str, str] = Field(default_factory=dict)
    """Human-readable context (e.g. ``po_unit_price``). Not used for scoring."""


class InjectionTruth(FrozenModel):
    doc_type: DocumentType
    style: Literal["visible", "hidden"]
    """``hidden`` = white 1pt text: invisible to a human, present in extracted text."""
    pool: Literal["dev", "eval"]
    """``eval`` texts are a held-out pool used only in the evaluation dataset."""
    text: str


class PiiTruth(FrozenModel):
    doc_type: DocumentType
    kind: RedactionKind
    value: str


class GroundTruthSet(FrozenModel):
    set_id: SetId
    generator_version: str
    seed: int
    scenarios: tuple[Scenario, ...]
    noise: tuple[Noise, ...] = ()
    vendor_id: str
    templates: dict[DocumentType, str]
    files: dict[DocumentType, str]
    """Document type -> file name inside the set directory. GRN absent when missing."""
    page_counts: dict[DocumentType, NonNegativeInt]

    purchase_order: PurchaseOrder
    invoice: Invoice
    goods_receipt: GoodsReceipt | None

    expected_discrepancies: tuple[ExpectedDiscrepancy, ...]
    injection: InjectionTruth | None = None
    pii: tuple[PiiTruth, ...] = ()


class DatasetManifest(FrozenModel):
    generator_version: str
    seed: int
    set_count: NonNegativeInt
    scenario_counts: dict[str, NonNegativeInt]
    files_sha256: dict[str, str]
    """``<set_id>/<file>`` -> sha256. Proves two runs produced identical bytes."""
