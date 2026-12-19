"""Locale-specific rendering of amounts, quantities and dates.

Variety here is deliberate: extraction must cope with ``1,23,450.00`` (Indian
grouping), ``1.234,50`` (European) and several date styles.
"""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum

CENT = Decimal("0.01")


def q2(value: Decimal) -> Decimal:
    """Quantize to cents, half-up (the convention used on every generated document)."""
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


class NumberStyle(StrEnum):
    WESTERN = "western"  # 1,234,567.89
    INDIAN = "indian"  # 12,34,567.89
    EUROPEAN = "european"  # 1.234.567,89


class DateStyle(StrEnum):
    ISO = "iso"  # 2026-12-18
    DMY_SLASH = "dmy_slash"  # 18/12/2026
    DMY_MON = "dmy_mon"  # 18-Dec-2026
    LONG_US = "long_us"  # December 18, 2026
    DMY_DOT = "dmy_dot"  # 18.12.2026


def _group_western(digits: str) -> str:
    return f"{int(digits):,}"


def _group_indian(digits: str) -> str:
    if len(digits) <= 3:
        return digits
    head, tail = digits[:-3], digits[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups) + "," + tail


def fmt_amount(value: Decimal, style: NumberStyle) -> str:
    value = q2(value)
    sign = "-" if value < 0 else ""
    integer, frac = f"{abs(value):.2f}".split(".")
    if style is NumberStyle.INDIAN:
        return f"{sign}{_group_indian(integer)}.{frac}"
    grouped = _group_western(integer)
    if style is NumberStyle.EUROPEAN:
        return f"{sign}{grouped.replace(',', '.')},{frac}"
    return f"{sign}{grouped}.{frac}"


def fmt_qty(value: Decimal, style: NumberStyle) -> str:
    text = f"{value.normalize():f}"
    if style is NumberStyle.EUROPEAN:
        text = text.replace(".", ",")
    return text


def fmt_percent(value: Decimal, style: NumberStyle) -> str:
    return fmt_qty(value, style)


_MONTHS = [
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
]  # fmt: skip


def fmt_date(value: date, style: DateStyle) -> str:
    match style:
        case DateStyle.ISO:
            return value.isoformat()
        case DateStyle.DMY_SLASH:
            return f"{value.day:02d}/{value.month:02d}/{value.year}"
        case DateStyle.DMY_MON:
            return f"{value.day:02d}-{_MONTHS[value.month - 1][:3]}-{value.year}"
        case DateStyle.LONG_US:
            return f"{_MONTHS[value.month - 1]} {value.day}, {value.year}"
        case DateStyle.DMY_DOT:
            return f"{value.day:02d}.{value.month:02d}.{value.year}"
