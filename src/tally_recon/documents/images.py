"""Decode an untrusted photo or scan and clean it up for OCR. Pillow only, no OCR here.

Only JPEG and PNG are decoded, and the pixel count is checked from the header before any
pixel is unpacked, so a small file cannot expand into a huge image. The OCR program never
sees the uploaded bytes: it gets a new PNG made from the cleaned pixels.
"""

from __future__ import annotations

import io
import itertools
import math
import struct
import warnings

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps
from PIL.JpegImagePlugin import JpegImageFile

from tally_recon.errors import CorruptDocumentError, DocumentTooLargeError

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MAX_PIXELS = 60_000_000
"""An ordinary JPEG is decoded at reduced size, so phone cameras up to 60 MP fit in memory."""
MAX_FULL_PIXELS = 16_000_000
"""PNG and progressive JPEG must be unpacked whole. A4 at 400 dpi still fits."""

PAGE_PX = 3000  # long side given to OCR: about 260 dpi on A4
CELL = 16  # the background is estimated on a grid of 16-pixel cells
WHITE_POINT = 215  # paler than this is paper; hides scanner grain
MAX_SKEW_DEG = 5.0
DESK_BORDER_SHARE = 0.6

_DECODE_FAILURES = (OSError, SyntaxError, ValueError, struct.error, EOFError)


def is_image(data: bytes) -> bool:
    return data.startswith((JPEG_MAGIC, PNG_MAGIC))


def load_image(data: bytes) -> Image.Image:
    """The picture as grayscale, upright according to its EXIF tag."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Pillow's own size warning; checked below
            image: Image.Image = Image.open(io.BytesIO(data), formats=("JPEG", "PNG"))
        reduced = isinstance(image, JpegImageFile) and "progressive" not in image.info
        limit = MAX_PIXELS if reduced else MAX_FULL_PIXELS
        if image.width * image.height > limit:
            raise DocumentTooLargeError(
                f"pixels={image.width}x{image.height} max={limit}",
                message="The image has too many pixels. Upload a smaller copy.",
            )
        if isinstance(image, JpegImageFile):
            image.draft("L", (PAGE_PX, PAGE_PX))  # never decodes below this size
        image.load()
        return _gray(ImageOps.exif_transpose(image))
    except Image.DecompressionBombError as exc:
        raise DocumentTooLargeError(
            "decompression bomb", message="The image has too many pixels. Upload a smaller copy."
        ) from exc
    except _DECODE_FAILURES as exc:
        raise CorruptDocumentError(f"image decode failure: {type(exc).__name__}") from exc


def _gray(image: Image.Image) -> Image.Image:
    if image.mode.startswith("I"):  # 16-bit: a plain conversion would clip it all to white
        return image.convert("I").point(lambda v: v * (1 / 256)).convert("L")
    if not image.has_transparency_data:
        return image.convert("L")
    image = image.convert("RGBA")
    paper = Image.new("L", image.size, 255)
    paper.paste(image.convert("L"), mask=image.getchannel("A"))
    return paper


def clean_page(image: Image.Image) -> Image.Image:
    """Even out the light, blank the desk around the page, and straighten the text."""
    scale = PAGE_PX / max(image.size)
    size = (max(CELL * 4, round(image.width * scale)), max(CELL * 4, round(image.height * scale)))
    page = image.resize(size, Image.Resampling.LANCZOS)

    cells = page.resize((size[0] // CELL, size[1] // CELL), Image.Resampling.BOX)
    # The widest dark band this still sees as print (not as shadow) is 9 cells.
    paper = cells.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(4))
    light = paper.resize(size, Image.Resampling.BILINEAR)
    page = ImageOps.invert(ImageChops.subtract(light, page))
    desk = _desk_mask(cells)
    if desk is not None:
        page.paste(255, mask=desk.resize(size, Image.Resampling.NEAREST))

    page = page.filter(ImageFilter.GaussianBlur(0.8))
    page = ImageOps.autocontrast(page, cutoff=(0.5, 0))
    page = _straighten(page)
    return page.point([min(255, v * 255 // WHITE_POINT) for v in range(256)])


def _percentile(image: Image.Image, share: float) -> int:
    counts, seen = image.histogram(), 0
    total = sum(counts)
    for value, count in enumerate(counts):
        seen += count
        if seen >= share * total:
            return value
    return 255  # pragma: no cover - the loop always reaches the total


def _desk_mask(cells: Image.Image) -> Image.Image | None:
    """The dark surface around a photographed page, or None.

    Only dark areas connected to the edge of the picture count, and only when most of the
    edge is dark: a dark letterhead that runs off the page must never be blanked.
    """
    limit = _percentile(cells, 0.8) * 0.62
    dark = cells.point([255 if v < limit else 0 for v in range(256)])
    w, h = dark.size
    strips = [(0, 0, w, 1), (0, h - 1, w, h), (0, 0, 1, h), (w - 1, 0, w, h)]
    border = b"".join(dark.crop(box).tobytes() for box in strips)
    if border.count(255) < DESK_BORDER_SHARE * len(border):
        return None
    framed = ImageOps.expand(dark, border=1, fill=255)
    ImageDraw.floodfill(framed, (0, 0), 128)
    mask = framed.crop((1, 1, w + 1, h + 1)).point([255 if v == 128 else 0 for v in range(256)])
    return mask.filter(ImageFilter.MaxFilter(3))


def _skew(page: Image.Image, top: int, bottom: int) -> float:
    """The rotation (degrees) that best lines the text of a band up with the pixel rows."""
    band = ImageOps.invert(page.crop((0, top, page.width, bottom)))
    height = max(80, round(band.height * 900 / band.width))
    band = band.resize((900, height), Image.Resampling.BOX)

    def sharpness(angle: float) -> int:
        turned = band.rotate(angle, Image.Resampling.BILINEAR, fillcolor=0)
        rows = turned.crop((60, 20, 840, height - 20))
        profile = rows.resize((1, rows.height), Image.Resampling.BOX).tobytes()
        return sum((a - b) ** 2 for a, b in itertools.pairwise(profile))

    # Ties (a blank band) go to the smallest angle.
    steps = sorted(range(int(-MAX_SKEW_DEG * 2), int(MAX_SKEW_DEG * 2) + 1), key=abs)
    coarse = max((s * 0.5 for s in steps), key=sharpness)
    return max((coarse + s * 0.1 for s in sorted(range(-4, 5), key=abs)), key=sharpness)


def _straighten(page: Image.Image) -> Image.Image:
    """Undo tilt, measured separately for the top and bottom half: a page photographed at
    an angle leans differently at each end."""
    w, h = page.size
    upper = math.tan(math.radians(_skew(page, 0, h // 2)))
    lower = math.tan(math.radians(_skew(page, h // 2, h)))
    at_top = (upper - (lower - upper) / 2) * w / 2
    at_bottom = (lower + (lower - upper) / 2) * w / 2
    if max(abs(at_top), abs(at_bottom)) < 1:
        return page
    corners = (0, -at_top, 0, h - at_bottom, w, h + at_bottom, w, at_top)  # NW SW SE NE
    return page.transform(
        (w, h), Image.Transform.QUAD, corners, Image.Resampling.BICUBIC, fillcolor=255
    )
