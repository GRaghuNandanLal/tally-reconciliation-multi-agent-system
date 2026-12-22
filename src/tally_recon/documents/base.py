"""What every document reader shares: the limits, the result, and the common checks."""

from __future__ import annotations

from dataclasses import dataclass

from tally_recon.errors import (
    DocumentTextTooLongError,
    DocumentTooLargeError,
    EmptyDocumentError,
    NoExtractableTextError,
)

MIN_TEXT_CHARS = 20  # below this a "text" layer is noise (page numbers, stray marks)


@dataclass(frozen=True)
class DocumentLimits:
    max_bytes: int
    max_pages: int
    max_chars: int
    max_ocr_pages: int = 3
    ocr_command: str = "tesseract"
    ocr_timeout_s: float = 60.0
    """Per page."""


@dataclass(frozen=True)
class DocumentText:
    page_count: int
    """0 when the format has no fixed pages (Word)."""
    text: str
    hidden_text: str = ""
    """Text a person opening the file would not see. Screened for instructions aimed at
    the AI, but never sent to a model."""
    ocr_pages: int = 0
    """Pages read from an image. Above 0, a person must check the values."""
    ocr_confidence: int | None = None
    """0-100, over all words read from images."""
    ocr_unsure_words: int = 0


def check_size(data: bytes, limits: DocumentLimits) -> None:
    if not data:
        raise EmptyDocumentError("zero-byte upload")
    if len(data) > limits.max_bytes:
        raise DocumentTooLargeError(f"size={len(data)} max={limits.max_bytes}")


def check_text(text: str, limits: DocumentLimits) -> str:
    """Return ``text`` stripped, or raise if there is too little or too much of it."""
    text = text.strip()
    if sum(not ch.isspace() for ch in text) < MIN_TEXT_CHARS:
        raise NoExtractableTextError(f"text_chars={len(text)}")
    if len(text) > limits.max_chars:
        raise DocumentTextTooLongError(f"chars={len(text)} max={limits.max_chars}")
    return text
