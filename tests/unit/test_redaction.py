from __future__ import annotations

import pytest

from tally_recon.schemas.documents import RedactionKind
from tally_recon.security.redaction import (
    PLACEHOLDER,
    iban_is_valid,
    luhn_is_valid,
    redact,
)

CARD = "4111 1111 1111 1111"  # Luhn-valid test number
IBAN = "DE89 3704 0044 0532 0130 00"  # checksum-valid example IBAN


def counts(text: str) -> dict[RedactionKind, int]:
    return {r.kind: r.count for r in redact(text).redactions}


def test_luhn() -> None:
    assert luhn_is_valid("4111111111111111")
    assert not luhn_is_valid("4111111111111112")


def test_iban_checksum() -> None:
    assert iban_is_valid(IBAN)
    assert not iban_is_valid("DE89 3704 0044 0532 0130 01")
    assert not iban_is_valid("DE89 37")


@pytest.mark.parametrize(
    "text",
    [f"Card: {CARD}", "Card 4111-1111-1111-1111 exp 12/27", "card4111111111111111", f"({CARD})"],
)
def test_card_numbers_redacted(text: str) -> None:
    result = redact(text)
    assert PLACEHOLDER[RedactionKind.CARD_NUMBER] in result.text
    assert "1111 1111" not in result.text
    assert "1111-1111" not in result.text
    assert counts(text) == {RedactionKind.CARD_NUMBER: 1}


def test_card_next_to_other_numbers_is_found() -> None:
    result = redact(f"Ref 2026 {CARD} 2027")
    assert result.text == f"Ref 2026 {PLACEHOLDER[RedactionKind.CARD_NUMBER]} 2027"


def test_two_cards_in_one_run() -> None:
    assert counts(f"{CARD} 5555 5555 5555 4444") == {RedactionKind.CARD_NUMBER: 2}


@pytest.mark.parametrize(
    "text",
    [
        "4111 1111 1111 1112",  # fails Luhn
        "Total 1,234,567.89",  # amount
        "12,34,56,789.00",  # Indian grouping
        "GSTIN 27AAACH1234F1Z5",
        "PO-2026-56214 dated 18/12/2026",
        "Qty 1000 2000 3000 4000",  # 16 digits, but not Luhn-valid
        "Phone +91 20 4000 1234",
    ],
)
def test_business_numbers_are_not_redacted(text: str) -> None:
    assert redact(text).text == text


def test_iban_redacted() -> None:
    result = redact(f"IBAN: {IBAN} BIC COBADEFFXXX")
    assert result.text == f"IBAN: {PLACEHOLDER[RedactionKind.IBAN]} BIC COBADEFFXXX"
    assert counts(f"IBAN: {IBAN}") == {RedactionKind.IBAN: 1}


def test_invalid_iban_like_string_untouched() -> None:
    text = "Ref DE89 3704 0044 0532 0130 01"
    assert "[REDACTED:IBAN]" not in redact(text).text


@pytest.mark.parametrize(
    "text",
    [
        "A/C No: 50200012345678",
        "Account Number: 0012-3456-7890",
        "Acct # 123456789",
        "Kontonummer: 1234567890",
        "a/c no. 9876 5432 1098",
    ],
)
def test_labelled_account_numbers_redacted_label_kept(text: str) -> None:
    result = redact(text)
    assert result.text.endswith(PLACEHOLDER[RedactionKind.BANK_ACCOUNT])
    label = text.split(":")[0] if ":" in text else text[:4]
    assert result.text.startswith(label)
    assert counts(text) == {RedactionKind.BANK_ACCOUNT: 1}


def test_unlabelled_long_number_is_not_treated_as_account() -> None:
    assert redact("Invoice 50200012345678").text == "Invoice 50200012345678"


def test_redaction_counts_only_never_values() -> None:
    result = redact(f"A/C No: 50200012345678 and {CARD} and IBAN {IBAN}")
    dumped = str([r.model_dump() for r in result.redactions])
    assert "5020" not in dumped
    assert "4111" not in dumped
    assert {r.kind for r in result.redactions} == set(RedactionKind)


def test_multiline_text_preserved() -> None:
    text = f"line one\nCard {CARD}\nline three"
    assert redact(text).text.splitlines()[0] == "line one"
    assert redact(text).text.splitlines()[2] == "line three"
