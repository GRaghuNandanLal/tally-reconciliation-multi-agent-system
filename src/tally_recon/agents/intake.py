"""Intake & Security Agent (deterministic).

For each uploaded file: validate it, extract text, redact bank/card numbers, and
neutralise instructions aimed at the AI. A rejected file produces an
``IntakeDocument(status=REJECTED, error=...)``; it never raises, so one bad file
cannot stop the others.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass

import structlog

from tally_recon.config import Settings
from tally_recon.documents.pdf import PdfLimits, read_pdf
from tally_recon.errors import DocumentError, PromptInjectionDetected
from tally_recon.schemas.common import DocumentType
from tally_recon.schemas.documents import IntakeDocument, IntakeStatus
from tally_recon.security.injection import scan
from tally_recon.security.redaction import redact

log = structlog.get_logger(__name__)

_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._ \-]")


@dataclass(frozen=True)
class Upload:
    doc_type: DocumentType
    filename: str
    data: bytes


def limits_from(settings: Settings) -> PdfLimits:
    return PdfLimits(
        max_bytes=settings.max_upload_bytes,
        max_pages=settings.max_pages,
        max_chars=settings.max_text_chars,
    )


def sanitize_filename(name: str) -> str:
    """Display-only name: basename, safe characters, bounded length."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = _UNSAFE_FILENAME.sub("_", base).strip(" .") or "document.pdf"
    return cleaned[:100]


def intake_document(upload: Upload, limits: PdfLimits) -> IntakeDocument:
    def document(**fields: object) -> IntakeDocument:
        return IntakeDocument.model_validate(
            {
                "doc_type": upload.doc_type,
                "filename": sanitize_filename(upload.filename),
                "sha256": hashlib.sha256(upload.data).hexdigest(),
                "size_bytes": len(upload.data),
                **fields,
            }
        )

    try:
        pdf = read_pdf(upload.data, limits)
    except DocumentError as exc:
        log.info("intake.rejected", doc_type=upload.doc_type, code=exc.code, detail=exc.detail)
        return document(page_count=0, status=IntakeStatus.REJECTED, error=exc.to_info())

    redacted = redact(pdf.text)
    scanned = scan(redacted.text)
    if scanned.findings:
        flagged = PromptInjectionDetected(f"rules={sorted({f.rule_id for f in scanned.findings})}")
        log.warning(
            "intake.prompt_injection",
            doc_type=upload.doc_type,
            code=flagged.code,
            detail=flagged.detail,
            lines=len({f.line_no for f in scanned.findings}),
        )
    return document(
        page_count=pdf.page_count,
        status=IntakeStatus.ACCEPTED,
        sanitized_text=scanned.text,
        redactions=redacted.redactions,
        injection_findings=scanned.findings,
    )


async def intake_all(
    uploads: list[Upload], limits: PdfLimits
) -> dict[DocumentType, IntakeDocument]:
    """Run intake for every upload concurrently (PDF parsing is CPU-bound: use threads)."""
    results = await asyncio.gather(
        *(asyncio.to_thread(intake_document, upload, limits) for upload in uploads)
    )
    return {doc.doc_type: doc for doc in results}
