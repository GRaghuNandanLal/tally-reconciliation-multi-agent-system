"""Photos, scans and hostile images for tests."""

from __future__ import annotations

import io
import os
import random
import shutil
import struct
import zlib

import pytest
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from evaluation.ocr import photo
from tests.support import demo

needs_tesseract = pytest.mark.skipif(
    shutil.which("tesseract") is None and not os.environ.get("CI"),  # CI must never skip
    reason="Tesseract is not installed",
)


def encode(image: Image.Image, fmt: str = "PNG", **options: object) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, fmt, **options)
    return buffer.getvalue()


def text_page(*lines: str, size: int = 34) -> Image.Image:
    page = Image.new("L", (1240, 1754), 255)
    draw = ImageDraw.Draw(page)
    for i, line in enumerate(lines):
        draw.text((110, 160 + i * 70), line, fill=0, font=ImageFont.load_default(size))
    return page


def rendered(pdf: bytes, dpi: int = 300) -> Image.Image:
    import pypdfium2

    document = pypdfium2.PdfDocument(pdf)
    try:
        return document[0].render(scale=dpi / 72, grayscale=True).to_pil().convert("L").copy()
    finally:
        document.close()


def photo_of(index: int, slot: str) -> bytes:
    """A phone photo of one of the demo set's documents."""
    built = demo(index)
    page = rendered(built.files[{s.value: n for s, n in built.truth.files.items()}[slot]])
    return photo(page, random.Random(7))


def scanned_pdf(page: Image.Image, *, hidden_text: str = "", pages: int = 1) -> bytes:
    """A picture filling the page, optionally with a scanner's invisible text layer."""
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(595, 842))
    for _ in range(pages):
        canvas.drawImage(ImageReader(page), 0, 0, 595, 842)
        if hidden_text:
            text = canvas.beginText(40, 800)
            text.setTextRenderMode(3)
            text.textLine(hidden_text)
            canvas.drawText(text)
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def huge_png(width: int, height: int) -> bytes:
    """A tiny file that claims to be an enormous picture."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    data = zlib.compress(b"\0" * 1000)
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", data) + chunk(b"IEND", b"")
    )
