"""Validate an uploaded PDF and extract its text. Synchronous, no LLM.

Checks run cheapest-first so a hostile file is rejected before expensive work:
empty -> size -> magic bytes -> parse (corrupt / encrypted) -> page count -> text
presence -> text length. Each failure raises the matching ``DocumentError``.

A scanned page is read with OCR instead. Scanners often add their own invisible text
layer; it is not trusted, because nobody looking at the page can see it or its mistakes.
"""

from __future__ import annotations

import io
import struct
import threading
import zlib
from functools import partial
from typing import Any

import pdfplumber
import pypdfium2  # type: ignore[import-untyped]
from pdfminer.pdfdocument import PDFEncryptionError, PDFPasswordIncorrect
from pdfminer.psexceptions import PSException
from pdfplumber.utils.exceptions import PdfminerException
from PIL import Image

from tally_recon.documents.base import (
    MIN_TEXT_CHARS,
    DocumentLimits,
    DocumentText,
    check_size,
    check_text,
)
from tally_recon.documents.images import PAGE_PX
from tally_recon.documents.ocr import (
    Word,
    as_text,
    average_confidence,
    check_readable,
    ocr_page,
    unsure,
)
from tally_recon.errors import (
    CorruptDocumentError,
    DocumentTooLargeError,
    EmptyDocumentError,
    EncryptedDocumentError,
    TooManyPagesError,
    UnsupportedDocumentTypeError,
)

PDF_MAGIC = b"%PDF-"
MAGIC_SEARCH_WINDOW = 1024  # the PDF spec allows leading junk before the header
SCAN_COVERAGE = 0.8  # one picture over this share of the page: a scan, whatever text it has
MAX_IMAGE_PIXELS = 30_000_000  # per page, all pictures together: A4 at 500 dpi

_pdfium = threading.Lock()
"""PDFium is not thread-safe, and uploads are read in parallel threads."""

# pdfplumber wraps most parser failures in PdfminerException, but malformed content
# streams can still surface raw errors during text extraction. These are the known
# failure types of the parser stack; anything else is a bug and must propagate.
_PARSER_FAILURES: tuple[type[BaseException], ...] = (
    PdfminerException,
    PSException,
    ValueError,
    KeyError,
    TypeError,
    IndexError,
    AttributeError,
    struct.error,
    zlib.error,
    RecursionError,
)


def _is_encryption_failure(exc: BaseException) -> bool:
    cause = exc.args[0] if isinstance(exc, PdfminerException) and exc.args else exc
    return isinstance(cause, PDFPasswordIncorrect | PDFEncryptionError)


def _is_scan(page: Any, text: str) -> bool:
    if not page.images:
        return False
    if sum(not ch.isspace() for ch in text) < MIN_TEXT_CHARS:
        return True
    x0, top, x1, bottom = page.bbox

    def covered(image: dict[str, Any]) -> float:
        width = min(image["x1"], x1) - max(image["x0"], x0)
        height = min(image["bottom"], bottom) - max(image["top"], top)
        return max(width, 0) * max(height, 0)

    return bool(max(map(covered, page.images)) >= SCAN_COVERAGE * page.width * page.height)


def _check_image_sizes(page: Any) -> None:
    pixels = sum(image["srcsize"][0] * image["srcsize"][1] for image in page.images)
    if pixels > MAX_IMAGE_PIXELS:
        raise DocumentTooLargeError(
            f"embedded images pixels={pixels} max={MAX_IMAGE_PIXELS}",
            message="A scanned page has too many pixels. Scan it at 300 dpi or less.",
        )


def _render(data: bytes, index: int) -> Image.Image:
    with _pdfium:
        try:
            pdf = pypdfium2.PdfDocument(data)
            try:
                page = pdf[index]
                scale = PAGE_PX / max(page.get_size())
                rendered: Image.Image = page.render(scale=scale, grayscale=True).to_pil()
                return rendered.convert("L").copy()  # no longer shares PDFium's memory
            finally:
                pdf.close()
        except pypdfium2.PdfiumError as exc:
            raise CorruptDocumentError("page could not be rendered") from exc


def read_pdf(data: bytes, limits: DocumentLimits) -> DocumentText:
    check_size(data, limits)
    if PDF_MAGIC not in data[:MAGIC_SEARCH_WINDOW]:
        raise UnsupportedDocumentTypeError("missing %PDF- header")

    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            page_count = len(pdf.pages)
            if page_count == 0:
                raise EmptyDocumentError("pdf has no pages")
            if page_count > limits.max_pages:
                raise TooManyPagesError(
                    f"pages={page_count} max={limits.max_pages}",
                    message=f"The document has {page_count} pages; the limit is {limits.max_pages}",
                )
            pages = [page.extract_text() or "" for page in pdf.pages]
            scans = [i for i, page in enumerate(pdf.pages) if _is_scan(page, pages[i])]
            if len(scans) > limits.max_ocr_pages:
                raise TooManyPagesError(
                    f"scanned pages={len(scans)} max={limits.max_ocr_pages}",
                    message=f"The document has {len(scans)} scanned pages; "
                    f"the limit is {limits.max_ocr_pages}",
                )
            for i in scans:
                _check_image_sizes(pdf.pages[i])
    except _PARSER_FAILURES as exc:
        if _is_encryption_failure(exc):
            raise EncryptedDocumentError("pdf requires a password") from exc
        raise CorruptDocumentError(f"parser failure: {type(exc).__name__}") from exc

    if not scans:
        return DocumentText(page_count=page_count, text=check_text("\n".join(pages), limits))
    hidden = "\n".join(pages[i] for i in scans)
    words: list[Word] = []
    for i in scans:
        found = ocr_page(partial(_render, data, i), limits)
        pages[i] = as_text(found)
        words += found
    text = check_text("\n".join(pages), limits)
    check_readable(words)
    return DocumentText(
        page_count=page_count,
        text=text,
        hidden_text=hidden,
        ocr_pages=len(scans),
        ocr_confidence=round(average_confidence(words)),
        ocr_unsure_words=unsure(words),
    )
