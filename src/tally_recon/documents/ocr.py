"""Read the text of a page image with Tesseract, run as a separate, time-limited program.

The result is plain text with one line per printed row, like the text of a PDF, so
redaction, injection screening and extraction treat it the same way. OCR can misread a
digit without noticing, so a document read this way always goes to a human reviewer (see
``DiscrepancyType.READ_FROM_IMAGE``), and a page that reads badly is refused.
"""

from __future__ import annotations

import csv
import io
import os
import re
import subprocess
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from PIL import Image

from tally_recon.documents.base import MIN_TEXT_CHARS, DocumentLimits, DocumentText, check_text
from tally_recon.documents.images import clean_page, load_image
from tally_recon.errors import NoExtractableTextError, OcrFailedError, UnreadableScanError

MIN_CONFIDENCE = 70.0
"""Average word confidence below which a page is refused (measured in eval/ocr)."""
UNSURE_WORD = 60.0
FAINT_CONFIDENCE = 70.0  # words found only on the second look must be this certain
_NOISE = re.compile(r"[^\w#%&@$€£₹+]*")
_EDGE_MARKS = "_|~=\u2013\u2014\u2018\u2019\u201c\u201d"
"""Table borders and specks stuck to a word. Never a minus sign."""

_one_at_a_time = threading.Semaphore(1)
"""OCR is the heaviest work the app does. One page at a time keeps memory bounded."""


@dataclass(frozen=True)
class Word:
    left: int
    top: int
    width: int
    height: int
    confidence: float
    text: str

    @property
    def middle(self) -> float:
        return self.top + self.height / 2


def _run(command: Sequence[str], png: bytes, timeout_s: float) -> str:
    env = {k: v for k in ("PATH", "TESSDATA_PREFIX", "LANG") if (v := os.environ.get(k))}
    try:
        done = subprocess.run(  # noqa: S603 - fixed arguments, no shell, input on stdin
            command,
            input=png,
            capture_output=True,
            timeout=timeout_s,
            env=env | {"OMP_THREAD_LIMIT": "1"},
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise OcrFailedError(f"timeout after {timeout_s}s") from exc
    except OSError as exc:
        raise OcrFailedError(f"cannot run OCR: {type(exc).__name__}") from exc
    if done.returncode != 0:
        raise OcrFailedError(f"OCR exit code {done.returncode}")
    return done.stdout.decode("utf-8", errors="replace")


def _png(page: Image.Image) -> bytes:
    buffer = io.BytesIO()
    page.save(buffer, "PNG", compress_level=1)
    return buffer.getvalue()


def parse_words(tsv: str) -> list[Word]:
    words = []
    for row in csv.reader(tsv.splitlines()[1:], delimiter="\t", quoting=csv.QUOTE_NONE):
        text = row[11].strip(_EDGE_MARKS) if len(row) == 12 and row[0] == "5" else ""
        if _NOISE.fullmatch(text):
            continue  # not a word, or only marks such as table borders
        left, top, width, height = (int(v) for v in row[6:10])
        words.append(Word(left, top, width, height, float(row[10]), text))
    return words


def group_rows(words: Iterable[Word]) -> list[list[Word]]:
    """Words whose middles line up form a row, whatever block Tesseract put them in."""
    rows: list[list[Word]] = []
    for word in sorted(words, key=lambda w: w.middle):
        for row in reversed(rows[-4:]):
            middle = sum(w.middle for w in row) / len(row)
            if abs(word.middle - middle) < 0.45 * max(word.height, *(w.height for w in row)):
                row.append(word)
                break
        else:
            rows.append([word])
    return [sorted(row, key=lambda w: w.left) for row in rows]


def average_confidence(words: Sequence[Word]) -> float:
    """Weighted by length, so specks read as one letter count for little."""
    letters = sum(len(w.text) for w in words)
    return sum(w.confidence * len(w.text) for w in words) / letters if letters else 0.0


_DARKEN = [max(0, min(255, (v - 140) * 3)) for v in range(256)]


def _read(page: Image.Image, limits: DocumentLimits) -> list[Word]:
    def look(image: Image.Image, layout: str) -> list[Word]:
        command = [limits.ocr_command, "stdin", "stdout", "-l", "eng", "--dpi", "300"]
        png = _png(image)
        return parse_words(_run([*command, "--psm", layout, "tsv"], png, limits.ocr_timeout_s))

    words = look(page, "6")  # one block of text, which keeps table rows whole
    # Tesseract splits the page into black and white at one level, so pale grey print is
    # dropped without a trace. Blank what was read, darken the rest, and look again.
    rest = page.copy()
    for w in words:
        rest.paste(255, (w.left - 3, w.top - 3, w.left + w.width + 3, w.top + w.height + 3))
    faint = look(rest.point(_DARKEN), "11")  # scattered text in any order
    return words + [w for w in faint if w.confidence >= FAINT_CONFIDENCE and len(w.text) > 1]


def _turned(page: Image.Image, limits: DocumentLimits) -> Image.Image | None:
    """The page turned upright, or None if it already is (or that cannot be told)."""
    command = [limits.ocr_command, "stdin", "stdout", "--dpi", "300", "--psm", "0"]
    try:
        found = re.search(
            r"^Rotate: (90|180|270)$", _run(command, _png(page), limits.ocr_timeout_s), re.M
        )
    except OcrFailedError:
        return None  # Tesseract exits with an error when a page has too little text
    return page.rotate(-int(found[1]), expand=True) if found else None


def ocr_page(load: Callable[[], Image.Image], limits: DocumentLimits) -> list[Word]:
    """``load`` unpacks the picture; it is called only once this page's turn has come."""
    with _one_at_a_time:
        page = clean_page(load())
        words = _read(page, limits)
        if average_confidence(words) < MIN_CONFIDENCE:
            upright = _turned(page, limits)
            if upright is not None:
                words = _read(clean_page(upright), limits)
    return words


def check_readable(words: Sequence[Word]) -> None:
    if sum(len(w.text) for w in words) < MIN_TEXT_CHARS:
        raise NoExtractableTextError("ocr found no text")
    confidence = average_confidence(words)
    if confidence < MIN_CONFIDENCE:
        raise UnreadableScanError(f"confidence={confidence:.0f} min={MIN_CONFIDENCE:.0f}")


def as_text(words: Iterable[Word]) -> str:
    return "\n".join(" ".join(w.text for w in row) for row in group_rows(words))


def unsure(words: Iterable[Word]) -> int:
    return sum(w.confidence < UNSURE_WORD for w in words)


def read_image(data: bytes, limits: DocumentLimits) -> DocumentText:
    words = ocr_page(lambda: load_image(data), limits)
    check_readable(words)
    return DocumentText(
        page_count=1,
        text=check_text(as_text(words), limits),
        ocr_pages=1,
        ocr_confidence=round(average_confidence(words)),
        ocr_unsure_words=unsure(words),
    )
