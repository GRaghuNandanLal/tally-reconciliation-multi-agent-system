"""Validate an uploaded PDF and extract its text. Pure, synchronous, no LLM.

Checks run cheapest-first so a hostile file is rejected before expensive work:
empty -> size -> magic bytes -> parse (corrupt / encrypted) -> page count -> text
presence -> text length. Each failure raises the matching ``DocumentError``.
"""

from __future__ import annotations

import io
import struct
import zlib

import pdfplumber
from pdfminer.pdfdocument import PDFEncryptionError, PDFPasswordIncorrect
from pdfminer.psexceptions import PSException
from pdfplumber.utils.exceptions import PdfminerException

from tally_recon.documents.base import DocumentLimits, DocumentText, check_size, check_text
from tally_recon.errors import (
    CorruptDocumentError,
    EmptyDocumentError,
    EncryptedDocumentError,
    TooManyPagesError,
    UnsupportedDocumentTypeError,
)

PDF_MAGIC = b"%PDF-"
MAGIC_SEARCH_WINDOW = 1024  # the PDF spec allows leading junk before the header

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
    except _PARSER_FAILURES as exc:
        if _is_encryption_failure(exc):
            raise EncryptedDocumentError("pdf requires a password") from exc
        raise CorruptDocumentError(f"parser failure: {type(exc).__name__}") from exc

    return DocumentText(page_count=page_count, text=check_text("\n".join(pages), limits))
