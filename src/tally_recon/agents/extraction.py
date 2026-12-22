"""Extraction Agent: one structured LLM call per accepted document, then normalization.

Returns an ``ExtractionOutcome`` per document holding a typed document **or** a typed
error. LLM, budget and extraction failures are scoped to that document; the other
documents are unaffected.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

import structlog
from pydantic import BaseModel

from tally_recon.agents.normalize import (
    normalize_goods_receipt,
    normalize_invoice,
    normalize_purchase_order,
)
from tally_recon.errors import (
    BudgetExceededError,
    ExtractionError,
    ExtractionFailedError,
    LLMError,
    WrongDocumentTypeError,
)
from tally_recon.llm.base import LLMRequest, StructuredLLM
from tally_recon.llm.prompts import extraction_prompt
from tally_recon.schemas.common import DocumentType, LLMUsage
from tally_recon.schemas.documents import (
    ExtractionOutcome,
    IntakeDocument,
    IntakeStatus,
    NormalizedDocument,
)
from tally_recon.schemas.llm import LLMGoodsReceipt, LLMInvoice, LLMPurchaseOrder

log = structlog.get_logger(__name__)

NODE = "extraction"

WIRE_SCHEMA: dict[DocumentType, type[BaseModel]] = {
    DocumentType.PURCHASE_ORDER: LLMPurchaseOrder,
    DocumentType.INVOICE: LLMInvoice,
    DocumentType.GOODS_RECEIPT: LLMGoodsReceipt,
}


def _normalize(wire: BaseModel, sha: str) -> NormalizedDocument:
    if isinstance(wire, LLMPurchaseOrder):
        return normalize_purchase_order(wire, sha)
    if isinstance(wire, LLMInvoice):
        return normalize_invoice(wire, sha)
    if isinstance(wire, LLMGoodsReceipt):
        return normalize_goods_receipt(wire, sha)
    raise TypeError(f"no normalizer for {type(wire).__name__}")


async def extract_document(doc: IntakeDocument, llm: StructuredLLM) -> ExtractionOutcome:
    if doc.status is not IntakeStatus.ACCEPTED:
        raise ValueError("extract_document called with a rejected document")  # caller bug
    system, user = extraction_prompt(
        doc.doc_type, doc.sanitized_text, doc.sha256, from_image=doc.ocr is not None
    )
    usage = LLMUsage()
    try:
        response = await llm.complete(
            LLMRequest(schema=WIRE_SCHEMA[doc.doc_type], system=system, user=user, node=NODE)
        )
        usage = response.usage
        detected = getattr(response.parsed, "detected_document_type", None)
        if detected != doc.doc_type.value:
            raise WrongDocumentTypeError(f"expected={doc.doc_type.value} detected={detected}")
        document = _normalize(response.parsed, doc.sha256)
        if not document.line_items:
            raise ExtractionFailedError("no line items extracted")
    except (LLMError, BudgetExceededError, ExtractionError) as exc:
        log.warning("extraction.failed", doc_type=doc.doc_type, code=exc.code, detail=exc.detail)
        return ExtractionOutcome(doc_type=doc.doc_type, error=exc.to_info(), usage=usage)
    return ExtractionOutcome(doc_type=doc.doc_type, document=document, usage=usage)


async def extract_all(
    documents: Mapping[DocumentType, IntakeDocument], llm: StructuredLLM
) -> dict[DocumentType, ExtractionOutcome]:
    """Extract every accepted document concurrently. Rejected documents are skipped."""
    accepted = [d for d in documents.values() if d.status is IntakeStatus.ACCEPTED]
    outcomes = await asyncio.gather(*(extract_document(d, llm) for d in accepted))
    return {o.doc_type: o for o in outcomes}
