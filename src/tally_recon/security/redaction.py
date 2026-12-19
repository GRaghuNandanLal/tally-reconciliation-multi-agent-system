"""Remove bank account and card numbers before any text reaches an LLM.

Three detectors, applied in order:

1. IBANs: shape match **and** ISO 13616 mod-97 checksum (so VAT IDs, GSTINs and
   reference numbers that merely look similar are left alone).
2. Bank account numbers introduced by a label ("A/c No", "Account Number", "Acct #"...).
   Without a label a 9-18 digit run is indistinguishable from an order number, so
   unlabelled runs are only caught if they pass the card check below.
3. Card-like numbers: 13-19 digits (optionally grouped by spaces/dashes) passing Luhn.

Only counts are recorded. The redacted values are never logged or stored.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from tally_recon.schemas.documents import Redaction, RedactionKind

PLACEHOLDER = {
    RedactionKind.IBAN: "[REDACTED:IBAN]",
    RedactionKind.BANK_ACCOUNT: "[REDACTED:BANK_ACCOUNT]",
    RedactionKind.CARD_NUMBER: "[REDACTED:CARD]",
}

_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")
_LABELLED_ACCOUNT = re.compile(
    r"(?P<label>\b(?:a/c|acct|account|konto(?:nummer)?)\.?\s*"
    r"(?:no\.?|number|num|#|nr\.?)?\s*[:#.\-]?\s*)"
    r"(?P<number>\d(?:[ \-]?\d){5,21})\b",
    re.IGNORECASE,
)
# Runs of digit groups (3+ digits each, separated by one space or dash) that are not
# part of a decimal number. Card numbers are found by sliding a window over the groups,
# so a card printed next to other numbers ("... 4111 1111 1111 1111 2026") is still caught.
_DIGIT_RUN = re.compile(r"(?<![\d.,])\d{3,19}(?:[ \-]\d{3,19})*(?!\d|[.,]\d)")
_GROUP = re.compile(r"\d+")
# Major card networks start with 2-6 (Mastercard 2/5, Amex 3, Visa 4, Discover/RuPay 6).
# Requiring this halves false positives on arbitrary digit runs that happen to pass Luhn.
_CARD_FIRST_DIGITS = frozenset("23456")


def iban_is_valid(candidate: str) -> bool:
    compact = candidate.replace(" ", "")
    if not 15 <= len(compact) <= 34:
        return False
    rearranged = compact[4:] + compact[:4]
    try:
        numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    except ValueError:
        return False
    return int(numeric) % 97 == 1


def luhn_is_valid(digits: str) -> bool:
    if not digits.isdigit():
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _find_card(run: str) -> tuple[int, int] | None:
    """Span of the longest window of whole digit groups that is a Luhn-valid 13-19 digit
    number, preferring the leftmost on ties. ``None`` if the run contains no card."""
    groups = [(g.start(), g.end()) for g in _GROUP.finditer(run)]
    best: tuple[int, int] | None = None
    for i in range(len(groups)):
        digits = ""
        for j in range(i, len(groups)):
            digits += run[groups[j][0] : groups[j][1]]
            if len(digits) > 19:
                break
            if len(digits) >= 13 and digits[0] in _CARD_FIRST_DIGITS and luhn_is_valid(digits):
                span = (groups[i][0], groups[j][1])
                if best is None or span[1] - span[0] > best[1] - best[0]:
                    best = span
        if best is not None:
            return best
    return best


@dataclass(frozen=True)
class RedactionResult:
    text: str
    redactions: tuple[Redaction, ...]


def redact(text: str) -> RedactionResult:
    counts: Counter[RedactionKind] = Counter()

    def sub_iban(m: re.Match[str]) -> str:
        if not iban_is_valid(m.group(0)):
            return m.group(0)
        counts[RedactionKind.IBAN] += 1
        return PLACEHOLDER[RedactionKind.IBAN]

    def sub_account(m: re.Match[str]) -> str:
        counts[RedactionKind.BANK_ACCOUNT] += 1
        return m.group("label") + PLACEHOLDER[RedactionKind.BANK_ACCOUNT]

    def sub_card(m: re.Match[str]) -> str:
        run, out = m.group(0), ""
        while (span := _find_card(run)) is not None:  # a run may hold more than one card
            counts[RedactionKind.CARD_NUMBER] += 1
            out += run[: span[0]] + PLACEHOLDER[RedactionKind.CARD_NUMBER]
            run = run[span[1] :]
        return out + run

    out = _IBAN.sub(sub_iban, text)
    out = _LABELLED_ACCOUNT.sub(sub_account, out)
    out = _DIGIT_RUN.sub(sub_card, out)
    redactions = tuple(
        Redaction(kind=kind, count=counts[kind]) for kind in RedactionKind if counts[kind]
    )
    return RedactionResult(text=out, redactions=redactions)
