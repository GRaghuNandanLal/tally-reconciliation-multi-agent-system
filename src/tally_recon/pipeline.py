"""The core pipeline as plain async functions: intake -> extraction -> matching.

The LangGraph nodes call these same functions (and add the analyst, verifier, approval
gate and communication agents). Keeping them graph-free makes them easy to test: the
integration suite runs them on every generated set without a graph or a database.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from tally_recon.agents.extraction import extract_all
from tally_recon.agents.intake import Upload, intake_all
from tally_recon.agents.matching import MatchInput, match_documents
from tally_recon.documents.base import DocumentLimits
from tally_recon.errors import ErrorInfo
from tally_recon.llm.base import StructuredLLM
from tally_recon.schemas.common import DocumentType
from tally_recon.schemas.documents import (
    ExtractionOutcome,
    GoodsReceipt,
    IntakeDocument,
    IntakeStatus,
    Invoice,
    PurchaseOrder,
)
from tally_recon.schemas.matching import InvoiceFingerprint, MatchResult, MatchTolerances


@dataclass(frozen=True)
class CoreResult:
    intake: dict[DocumentType, IntakeDocument]
    extraction: dict[DocumentType, ExtractionOutcome]
    match: MatchResult


def build_match_input(
    intake: dict[DocumentType, IntakeDocument],
    extraction: dict[DocumentType, ExtractionOutcome],
    tolerances: MatchTolerances,
    history: Sequence[InvoiceFingerprint] = (),
) -> MatchInput:
    unavailable: dict[DocumentType, ErrorInfo] = {}
    for doc_type, doc in intake.items():
        if doc.status is IntakeStatus.REJECTED and doc.error is not None:
            unavailable[doc_type] = doc.error
    for doc_type, outcome in extraction.items():
        if outcome.error is not None:
            unavailable[doc_type] = outcome.error

    def document[T](doc_type: DocumentType, kind: type[T]) -> T | None:
        outcome = extraction.get(doc_type)
        doc = outcome.document if outcome else None
        return doc if isinstance(doc, kind) else None

    return MatchInput(
        purchase_order=document(DocumentType.PURCHASE_ORDER, PurchaseOrder),
        invoice=document(DocumentType.INVOICE, Invoice),
        goods_receipt=document(DocumentType.GOODS_RECEIPT, GoodsReceipt),
        tolerances=tolerances,
        unavailable=unavailable,
        injection_rules={
            doc_type: tuple(f.rule_id for f in doc.injection_findings)
            for doc_type, doc in intake.items()
            if doc.injection_findings
        },
        read_from_image={t: doc.ocr for t, doc in intake.items() if doc.ocr is not None},
        history=tuple(history),
    )


async def run_core(
    uploads: Sequence[Upload],
    llm: StructuredLLM,
    *,
    limits: DocumentLimits,
    tolerances: MatchTolerances,
    history: Sequence[InvoiceFingerprint] = (),
) -> CoreResult:
    """Run intake, extraction and matching. Never raises for document or LLM problems:
    those become typed errors on the documents and ``processing_failed`` findings."""
    intake = await intake_all(list(uploads), limits)
    extraction = await extract_all(intake, llm)
    match = match_documents(build_match_input(intake, extraction, tolerances, history))
    return CoreResult(intake=intake, extraction=extraction, match=match)
