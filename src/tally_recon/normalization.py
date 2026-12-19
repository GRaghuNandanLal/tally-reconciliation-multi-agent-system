"""Deterministic normalisation: identities (vendor, SKU, references) and printed values
(amounts, quantities, dates, currencies). Shared by extraction, matching and the data
generator. Nothing here guesses: an ambiguous input returns ``None``.

Keeping these in one place guarantees the generator's ground truth and the matcher
agree on what "the same vendor" or "the same SKU" means.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from decimal import Decimal

_LEGAL_SUFFIXES = frozenset(
    {
        "pvt", "private", "ltd", "limited", "llc", "llp", "inc", "incorporated", "gmbh",
        "ag", "kg", "plc", "co", "corp", "corporation", "company",
    }
)  # fmt: skip
_TOKEN = re.compile(r"[a-z0-9]+")
_NON_ALNUM = re.compile(r"[^A-Z0-9]")


def _ascii_fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def vendor_key(name: str) -> str:
    """Comparable vendor identity: case-folded, accents and punctuation removed,
    trailing legal-form words dropped.

    >>> vendor_key("Kaveri Industrial Supplies Pvt. Ltd.")
    'kaveri industrial supplies'
    >>> vendor_key("ELBTAL Präzisionsteile GmbH")
    'elbtal prazisionsteile'
    """
    tokens = _TOKEN.findall(_ascii_fold(name).casefold())
    core = list(tokens)
    while core and core[-1] in _LEGAL_SUFFIXES:
        core.pop()
    return " ".join(core or tokens)


def sku_key(sku: str) -> str:
    """Comparable SKU: upper-case alphanumerics only (``fst-1001`` == ``FST 1001``).

    >>> sku_key(" fst-1001 ")
    'FST1001'
    """
    return _NON_ALNUM.sub("", _ascii_fold(sku).upper())


def reference_key(ref: str) -> str:
    """Comparable document reference (PO/invoice numbers): same rule as SKUs."""
    return sku_key(ref)


# --------------------------------------------------------------------------- #
# Numbers
# --------------------------------------------------------------------------- #
_NOT_NUMERIC = re.compile(r"[^\d,.\-]")
_ENDS_DECIMAL_COMMA = re.compile(r"\d,\d{1,2}$")
_ENDS_DECIMAL_DOT = re.compile(r"\d\.\d{1,2}$")
_EURO_THOUSANDS = re.compile(r"^\d{1,3}(?:\.\d{3}){2,}$")
_WESTERN_GROUPS = re.compile(r"^\d{1,3}(?:,\d{3})+$")
_INDIAN_GROUPS = re.compile(r"^\d{1,2}(?:,\d{2})*,\d{3}$")
MAX_DECIMAL_PLACES = 4


def _numeric_core(raw: str) -> str:
    return _NOT_NUMERIC.sub("", raw)


def detect_decimal_comma(raw_values: list[str]) -> bool:
    """Infer the document's decimal separator from all of its numeric strings.

    A document is "decimal comma" (``1.234,50``) when more values end in ``,d``/``,dd``
    than in ``.d``/``.dd``. Deciding per document, not per value, resolves strings like
    ``1.234`` (1234 in a German invoice, 1.234 nowhere in our domain).
    """
    comma = dot = 0
    for raw in raw_values:
        core = _numeric_core(raw)
        if _ENDS_DECIMAL_COMMA.search(core) or _EURO_THOUSANDS.match(core):
            comma += 1
        elif _ENDS_DECIMAL_DOT.search(core):
            dot += 1
    return comma > dot


def parse_number(raw: str, *, decimal_comma: bool) -> Decimal | None:
    """Parse a printed amount or quantity, or return ``None`` if it is not unambiguous.

    Handles currency symbols/codes and unit suffixes (``USD 1,234.50``, ``12.5 kg``),
    western (``1,234,567.89``), Indian (``12,34,567.89``) and European (``1.234,50``)
    grouping, and negatives as ``-x``, ``x-`` or ``(x)``. Invalid grouping such as
    ``12,34.5,6`` returns ``None`` instead of a guess.
    """
    text = raw.strip()
    negative = text.startswith("(") and text.endswith(")")
    core = _numeric_core(text)
    if core.endswith("-") or core.startswith("-"):
        negative = True
        core = core.strip("-")
    if not core or "-" in core:
        return None

    dec_sep, group_sep = (",", ".") if decimal_comma else (".", ",")
    if core.count(dec_sep) > 1:
        return None
    int_part, _, frac = core.partition(dec_sep)
    if group_sep in frac or len(frac) > MAX_DECIMAL_PLACES:
        return None
    if group_sep in int_part:
        normalised = int_part.replace(group_sep, ",")
        if not (_WESTERN_GROUPS.match(normalised) or _INDIAN_GROUPS.match(normalised)):
            return None
        int_part = int_part.replace(group_sep, "")
    if not (int_part or frac) or not (int_part + frac).isdigit():
        return None
    value = Decimal(f"{int_part or '0'}.{frac}" if frac else int_part)
    return -value if negative else value


# --------------------------------------------------------------------------- #
# Dates
# --------------------------------------------------------------------------- #
_MONTHS = {
    name: i
    for i, names in enumerate(
        [
            ("jan", "january", "januar", "jänner"),
            ("feb", "february", "februar"),
            ("mar", "march", "mär", "märz", "maerz"),
            ("apr", "april"),
            ("may", "mai"),
            ("jun", "june", "juni"),
            ("jul", "july", "juli"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october", "okt", "oktober"),
            ("nov", "november"),
            ("dec", "december", "dez", "dezember"),
        ],
        start=1,
    )
    for name in names
}
_ISO_DATE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_NUMERIC_DATE = re.compile(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4}|\d{2})$")
_DAY_MONTH_YEAR = re.compile(r"^(\d{1,2})\.?[\s\-/]+([^\W\d_]+)\.?[\s\-/,]+(\d{4})$")
_MONTH_DAY_YEAR = re.compile(r"^([^\W\d_]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})$")


def _year(text: str) -> int:
    year = int(text)
    return 2000 + year if year < 100 else year


def _safe_date(year: int, month: int, day: int) -> date | None:
    if not 2000 <= year <= 2100:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_date(raw: str) -> date | None:
    """Parse a printed date, or ``None``.

    Numeric ``a/b/yyyy`` is read day-first (the buyer is in India) unless that is
    impossible and month-first is not (``12/25/2026``). Supports ISO, ``18-Dec-2026``,
    ``18 December 2026``, ``December 18, 2026``, ``18.12.2026`` and German month names.
    """
    text = " ".join(raw.strip().split())
    if m := _ISO_DATE.match(text):
        return _safe_date(int(m[1]), int(m[2]), int(m[3]))
    if m := _NUMERIC_DATE.match(text):
        a, b, year = int(m[1]), int(m[2]), _year(m[3])
        if b > 12 >= a:
            return _safe_date(year, a, b)
        return _safe_date(year, b, a)
    if (m := _DAY_MONTH_YEAR.match(text)) and (month := _MONTHS.get(m[2].casefold())):
        return _safe_date(int(m[3]), month, int(m[1]))
    if (m := _MONTH_DAY_YEAR.match(text)) and (month := _MONTHS.get(m[1].casefold())):
        return _safe_date(int(m[3]), month, int(m[2]))
    return None


# --------------------------------------------------------------------------- #
# Currency
# --------------------------------------------------------------------------- #
_CURRENCY_ALIASES = {
    "₹": "INR", "rs": "INR", "rs.": "INR", "inr": "INR", "rupee": "INR", "rupees": "INR",
    "$": "USD", "us$": "USD", "usd": "USD", "dollar": "USD", "dollars": "USD",
    "€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR",
    "£": "GBP", "gbp": "GBP", "pound": "GBP", "pounds": "GBP",
}  # fmt: skip
ISO_4217_COMMON = frozenset(
    {
        "AED", "AUD", "BDT", "BRL", "CAD", "CHF", "CNY", "CZK", "DKK", "EUR", "GBP", "HKD",
        "IDR", "ILS", "INR", "JPY", "KRW", "LKR", "MXN", "MYR", "NOK", "NPR", "NZD", "PHP",
        "PKR", "PLN", "QAR", "SAR", "SEK", "SGD", "THB", "TRY", "TWD", "USD", "VND", "ZAR",
    }
)  # fmt: skip
_CURRENCY_TOKEN = re.compile(r"[A-Za-z]{2,7}\$?\.?|[₹$€£]")


def parse_currency(raw: str) -> str | None:
    """Map a printed currency (code, symbol or name) to an ISO 4217 code, or ``None``.

    A string naming two different currencies (``USD/INR``) is ambiguous and returns ``None``.
    """
    found = set()
    for token in _CURRENCY_TOKEN.findall(raw):
        key = token.casefold()
        if key in _CURRENCY_ALIASES:
            found.add(_CURRENCY_ALIASES[key])
        elif token.isupper() and token in ISO_4217_COMMON:  # "try" is a word, "TRY" a code
            found.add(token)
    return found.pop() if len(found) == 1 else None
