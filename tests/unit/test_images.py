"""Decoding and cleaning untrusted pictures. No OCR program is needed here."""

from __future__ import annotations

import random

import pytest
from PIL import Image, ImageDraw

from evaluation.ocr import photo
from tally_recon.documents.images import clean_page, load_image
from tally_recon.errors import CorruptDocumentError, DocumentTooLargeError
from tests.image_factory import encode, huge_png, text_page


@pytest.mark.parametrize("size", [(20_000, 20_000), (60_000, 60_000)])
def test_pixel_count_is_checked_before_decoding(size: tuple[int, int]) -> None:
    with pytest.raises(DocumentTooLargeError) as exc:
        load_image(huge_png(*size))
    assert "too many pixels" in exc.value.safe_message


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_damaged_images_are_corrupt(fmt: str) -> None:
    whole = encode(text_page("Some text"), fmt)
    for data in (whole[: len(whole) // 2], whole[:40], whole[:12] + b"\0" * 200):
        with pytest.raises(CorruptDocumentError):
            load_image(data)


def test_only_jpeg_and_png_decoders_are_reachable() -> None:
    with pytest.raises(CorruptDocumentError):
        load_image(encode(text_page("x"), "GIF"))


def test_camera_orientation_is_applied() -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # stored lying on its side
    assert load_image(encode(Image.new("L", (400, 200), 255), "JPEG", exif=exif)).size == (200, 400)


def test_transparent_background_becomes_white_paper() -> None:
    loaded = load_image(encode(Image.new("RGBA", (50, 50), (0, 0, 0, 0))))
    assert loaded.getpixel((25, 25)) == 255


def test_sixteen_bit_scan_is_not_washed_out() -> None:
    dark = load_image(encode(Image.new("I;16", (50, 50), 20_000)))
    assert dark.getpixel((25, 25)) == 20_000 // 256


@pytest.mark.parametrize(("fmt", "options"), [("PNG", {}), ("JPEG", {"progressive": True})])
def test_formats_that_unpack_whole_have_a_lower_limit(fmt: str, options: dict[str, bool]) -> None:
    """A 0.4 MB transparent PNG once took over 600 MB of memory."""
    with pytest.raises(DocumentTooLargeError):
        load_image(encode(Image.new("L", (4100, 4100), 255), fmt, **options))


def test_large_jpeg_is_decoded_at_reduced_size() -> None:
    loaded = load_image(encode(Image.new("L", (7000, 7000), 200), "JPEG"))
    assert 3000 <= loaded.width < 7000


def test_desk_around_a_photographed_page_is_blanked() -> None:
    cleaned = clean_page(load_image(photo(text_page("Total 12.50"), random.Random(1))))
    w, h = cleaned.size
    edge = cleaned.crop((0, h // 3, w // 60, h // 2)).tobytes()
    assert sum(edge) / len(edge) > 250


def test_dark_letterhead_running_off_the_page_is_kept() -> None:
    page = text_page("Total 12.50")
    ImageDraw.Draw(page).rectangle((0, 0, page.width, 60), fill=20)
    cleaned = clean_page(page)
    band = cleaned.crop((cleaned.width // 4, 20, cleaned.width // 2, 60)).tobytes()
    assert sum(band) / len(band) < 130  # blanked would be 255


@pytest.mark.parametrize("angle", [-3.0, 2.0])
def test_tilted_text_is_straightened(angle: float) -> None:
    page = text_page(*["MMMMMMMMMMMMMMMMMMMMMMMMMMMMM"] * 18)

    def blank_rows(image: Image.Image) -> int:
        middle = clean_page(image).crop((400, 300, 1700, 2000))
        rows = middle.resize((1, middle.height), Image.Resampling.BOX).tobytes()
        return sum(v > 250 for v in rows)

    tilted = page.rotate(angle, Image.Resampling.BICUBIC, fillcolor=255)
    assert blank_rows(tilted) > 0.8 * blank_rows(page) > 0


def test_blank_and_tiny_pictures_do_not_crash() -> None:
    for size in ((1, 1), (3, 900), (900, 3), (1240, 1754)):
        clean_page(load_image(encode(Image.new("L", size, 255))))
