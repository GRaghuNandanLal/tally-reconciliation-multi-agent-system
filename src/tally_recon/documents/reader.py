"""Pick the reader for an upload from its bytes. The filename is never trusted."""

from __future__ import annotations

from tally_recon.documents.base import DocumentLimits, DocumentText, check_size
from tally_recon.documents.docx import OLE_MAGIC, ZIP_MAGIC, read_docx, reject_ole
from tally_recon.documents.images import is_image
from tally_recon.documents.ocr import read_image
from tally_recon.documents.pdf import read_pdf


def read_document(data: bytes, limits: DocumentLimits) -> DocumentText:
    check_size(data, limits)
    if data.startswith(ZIP_MAGIC):
        return read_docx(data, limits)
    if data.startswith(OLE_MAGIC):
        reject_ole(data)
    if is_image(data):
        return read_image(data, limits)
    return read_pdf(data, limits)
