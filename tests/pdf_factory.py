"""Build small PDFs in memory for tests (reportlab, deterministic)."""

from __future__ import annotations

import io

from reportlab import rl_config
from reportlab.lib import pdfencrypt
from reportlab.pdfgen.canvas import Canvas

rl_config.invariant = 1


def make_pdf(
    pages: list[list[str]] | None = None, *, password: str | None = None, font_size: int = 10
) -> bytes:
    """One page per entry; each string is drawn on its own line."""
    pages = [["Hello invoice text for testing purposes"]] if pages is None else pages
    buf = io.BytesIO()
    encrypt = pdfencrypt.StandardEncryption(password) if password else None
    canvas = Canvas(buf, encrypt=encrypt)
    for lines in pages:
        canvas.setFont("Helvetica", font_size)
        y = 800
        for line in lines:
            canvas.drawString(40, y, line)
            y -= font_size + 4
        canvas.showPage()
    canvas.save()
    return buf.getvalue()


def make_image_only_pdf() -> bytes:
    """A page with drawn shapes and no text layer (like a scan)."""
    buf = io.BytesIO()
    canvas = Canvas(buf)
    canvas.rect(50, 50, 400, 600, fill=1)
    canvas.showPage()
    canvas.save()
    return buf.getvalue()
