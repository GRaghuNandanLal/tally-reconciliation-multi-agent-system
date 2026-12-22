"""How reliably are photos and scans read? Measured on degraded copies of eval documents.

Each page is rendered, damaged in a seeded, repeatable way (an office scanner, or a phone
photo taken at an angle in uneven light) and read back with the app's own reader. Every
value the extraction step needs is then looked up in the text, exactly as printed. No
language model is involved, so this measures reading only, and it costs nothing.
"""

from __future__ import annotations

import io
import random
import re
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pypdfium2  # type: ignore[import-untyped]
from PIL import Image, ImageChops, ImageFilter
from pydantic import BaseModel

from datagen.echo import echo_goods_receipt, echo_invoice, echo_purchase_order
from tally_recon.documents.base import DocumentLimits
from tally_recon.documents.reader import read_document
from tally_recon.errors import DocumentError
from tally_recon.schemas.ground_truth import GroundTruthSet
from tally_recon.schemas.llm import LLMField

KINDS = ("scan", "photo")
NUMBERS = frozenset(
    {"quantity", "quantity_received", "unit_price", "line_total", "subtotal", "tax_amount", "total"}
)
_pdfium = threading.Lock()


def render(pdf: Path, dpi: int = 300) -> Image.Image:
    with _pdfium:
        document = pypdfium2.PdfDocument(pdf)
        try:
            page: Image.Image = document[0].render(scale=dpi / 72, grayscale=True).to_pil()
            return page.convert("L").copy()
        finally:
            document.close()


def _noise(image: Image.Image, sigma: float, rng: random.Random) -> Image.Image:
    # Image.effect_noise cannot be seeded; a tiled block of seeded noise can.
    grey = bytes(max(0, min(255, round(rng.gauss(128, sigma)))) for _ in range(256 * 256))
    tile = Image.frombytes("L", (256, 256), grey)
    grain = Image.new("L", image.size)
    for x in range(0, image.width, 256):
        for y in range(0, image.height, 256):
            grain.paste(tile.rotate(90 * rng.randrange(4)), (x, y))
    return ImageChops.add(image, grain, 1, -128)


def _jpeg(image: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def scan(page: Image.Image, rng: random.Random) -> bytes:
    """An office scanner: 200 dpi, slightly crooked, grainy."""
    small = page.resize((page.width * 2 // 3, page.height * 2 // 3), Image.Resampling.LANCZOS)
    turned = small.rotate(rng.uniform(-0.7, 0.7), Image.Resampling.BICUBIC, fillcolor=250)
    return _jpeg(_noise(turned, 14, rng), 70)


def photo(page: Image.Image, rng: random.Random) -> bytes:
    """A phone photo: on a dark desk, at an angle, a shadow across it, a little soft."""
    w, h = page.size
    width, height = int(w * 1.12), int(h * 1.12)
    desk = Image.new("L", (width, height), 95)
    desk.paste(page, ((width - w) // 2, (height - h) // 2))

    def off(size: int) -> float:
        return size * rng.uniform(0, 0.035)

    left, right = (off(width), off(width)), (width - off(width), width - off(width))
    corners = (
        left[0],
        off(height),
        left[1],
        height - off(height),
        right[0],
        height - off(height),
        right[1],
        off(height),
    )
    shot = desk.transform((width, height), Image.Transform.QUAD, corners, Image.Resampling.BICUBIC)
    shot = shot.rotate(rng.uniform(-2, 2), Image.Resampling.BICUBIC, fillcolor=95)
    shade = Image.linear_gradient("L").rotate(rng.choice([0, 90, 180, 270]), expand=True)
    shade = shade.resize((width, height)).point([150 + v * 105 // 255 for v in range(256)])
    shot = ImageChops.multiply(shot, shade).filter(ImageFilter.GaussianBlur(rng.uniform(0.8, 1.5)))
    return _jpeg(_noise(shot, 16, rng), 75)


def printed_values(model: BaseModel, name: str = "") -> Iterator[tuple[str, str]]:
    """(field name, value exactly as printed) for every field of a wire response."""
    for key, value in model:
        if isinstance(value, LLMField):
            if value.value is not None:
                yield key, value.value
        elif isinstance(value, list):
            for item in value:
                yield from printed_values(item, key)


@dataclass
class PageScore:
    set_id: str
    document: str
    kind: str
    refused: str | None = None
    confidence: int = 0
    found: Counter[str] = field(default_factory=Counter)
    asked: Counter[str] = field(default_factory=Counter)
    missed: list[tuple[str, str]] = field(default_factory=list)


def score_page(
    pdf: Path, truth: GroundTruthSet, document: str, kind: str, seed: int, limits: DocumentLimits
) -> PageScore:
    rng = random.Random(f"{seed}:{truth.set_id}:{document}:{kind}")
    damaged = {"scan": scan, "photo": photo}[kind](render(pdf), rng)
    result = PageScore(truth.set_id, document, kind)
    echo: dict[str, Callable[[GroundTruthSet], BaseModel | None]] = {
        "purchase_order": echo_purchase_order,
        "invoice": echo_invoice,
        "goods_receipt": echo_goods_receipt,
    }
    wire = echo[document](truth)
    if wire is None:
        raise ValueError("no such document in this set")
    values = list(printed_values(wire))
    result.asked.update(k for k, _ in values)
    try:
        content = read_document(damaged, limits)
    except DocumentError as exc:
        result.refused = exc.code.value
        return result
    result.confidence = content.ocr_confidence or 0
    # Spaces are ignored: "1 m" read as "1m" is the same value to a reader and to the matcher.
    for value, wanted in Counter(values).items():
        letters = [re.escape(ch) for ch in value[1] if not ch.isspace()]
        pattern = rf"(?<![\w.,]){r'[^\S\n]*'.join(letters)}(?!\w|[.,]\d)"
        hits = min(wanted, len(re.findall(pattern, content.text)))
        result.found[value[0]] += hits
        if hits < wanted:
            result.missed.append(value)
    return result
