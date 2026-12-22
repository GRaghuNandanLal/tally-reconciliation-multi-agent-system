from __future__ import annotations

import pytest

from tally_recon.documents.base import DocumentLimits
from tally_recon.documents.pdf import read_pdf
from tally_recon.errors import (
    CorruptDocumentError,
    DocumentTextTooLongError,
    DocumentTooLargeError,
    EmptyDocumentError,
    EncryptedDocumentError,
    ErrorCode,
    NoExtractableTextError,
    TooManyPagesError,
    UnsupportedDocumentTypeError,
)
from tests.pdf_factory import make_image_only_pdf, make_pdf

LIMITS = DocumentLimits(max_bytes=200_000, max_pages=3, max_chars=5_000)


def test_reads_text_and_page_count() -> None:
    result = read_pdf(make_pdf([["Invoice INV-1 total 100.00"], ["Page two text here ok"]]), LIMITS)
    assert result.page_count == 2
    assert "INV-1" in result.text
    assert "Page two" in result.text


@pytest.mark.covers(ErrorCode.DOC_EMPTY)
def test_empty_bytes() -> None:
    with pytest.raises(EmptyDocumentError):
        read_pdf(b"", LIMITS)


@pytest.mark.covers(ErrorCode.DOC_TOO_LARGE)
def test_too_large_checked_before_parsing() -> None:
    with pytest.raises(DocumentTooLargeError):
        read_pdf(b"%PDF-" + b"x" * LIMITS.max_bytes, LIMITS)


@pytest.mark.covers(ErrorCode.DOC_UNSUPPORTED_TYPE)
@pytest.mark.parametrize(
    "data",
    [b"<html><body>invoice</body></html>", b"PK\x03\x04zipfile", b"\x89PNG\r\n\x1a\n" + b"0" * 50],
)
def test_non_pdf_rejected_by_magic_bytes(data: bytes) -> None:
    with pytest.raises(UnsupportedDocumentTypeError):
        read_pdf(data, LIMITS)


def test_pdf_header_after_short_preamble_is_accepted() -> None:
    result = read_pdf(b"\n\n" + make_pdf(), LIMITS)
    assert result.page_count == 1


@pytest.mark.covers(ErrorCode.DOC_CORRUPT)
@pytest.mark.parametrize("cut", [60, 400])
def test_truncated_pdf_is_corrupt(cut: int) -> None:
    with pytest.raises(CorruptDocumentError):
        read_pdf(make_pdf()[:cut], LIMITS)


@pytest.mark.covers(ErrorCode.DOC_CORRUPT)
def test_garbage_after_header_is_corrupt() -> None:
    with pytest.raises(CorruptDocumentError):
        read_pdf(b"%PDF-1.4\n" + bytes(range(256)) * 20, LIMITS)


@pytest.mark.covers(ErrorCode.DOC_PASSWORD_PROTECTED)
def test_password_protected_pdf() -> None:
    with pytest.raises(EncryptedDocumentError):
        read_pdf(make_pdf(password="secret"), LIMITS)


@pytest.mark.covers(ErrorCode.DOC_TOO_MANY_PAGES)
def test_too_many_pages() -> None:
    with pytest.raises(TooManyPagesError) as info:
        read_pdf(make_pdf([["page text long enough"]] * 4), LIMITS)
    assert "limit is 3" in info.value.to_info().message


@pytest.mark.covers(ErrorCode.DOC_NO_TEXT)
def test_image_only_pdf_has_no_text() -> None:
    with pytest.raises(NoExtractableTextError):
        read_pdf(make_image_only_pdf(), LIMITS)


@pytest.mark.covers(ErrorCode.DOC_NO_TEXT)
def test_blank_page_has_no_text() -> None:
    with pytest.raises(NoExtractableTextError):
        read_pdf(make_pdf([[]]), LIMITS)


@pytest.mark.covers(ErrorCode.DOC_TEXT_TOO_LONG)
def test_text_too_long() -> None:
    lines = ["Lorem ipsum dolor sit amet consectetur adipiscing elit sed do"] * 55
    with pytest.raises(DocumentTextTooLongError):
        read_pdf(make_pdf([lines, lines]), LIMITS)


def test_errors_carry_no_document_content() -> None:
    with pytest.raises(UnsupportedDocumentTypeError) as info:
        read_pdf(b"secret-account-1234567890 not a pdf", LIMITS)
    assert "secret" not in str(info.value)
    assert "secret" not in info.value.to_info().message
