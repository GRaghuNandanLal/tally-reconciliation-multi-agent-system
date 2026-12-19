"""Printed-value parsers: amounts, quantities, dates and currencies."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from datagen.formatting import DateStyle, NumberStyle, fmt_amount, fmt_date, fmt_qty
from tally_recon.normalization import (
    detect_decimal_comma,
    parse_currency,
    parse_date,
    parse_number,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1250", "1250"),
        ("1,250.00", "1250.00"),
        ("1,234,567.89", "1234567.89"),
        ("12,34,567.89", "1234567.89"),  # Indian lakh grouping
        ("₹ 12,34,567.89", "1234567.89"),
        ("USD 1,234.50", "1234.50"),
        ("$1,234.50", "1234.50"),
        ("1,234.50 USD", "1234.50"),
        ("12.5 kg", "12.5"),
        ("0.75", "0.75"),
        (".5", "0.5"),
        ("-120.00", "-120.00"),
        ("120.00-", "-120.00"),
        ("(120.00)", "-120.00"),
        ("1,000", "1000"),
        ("0.1234", "0.1234"),
    ],
)
def test_parse_number_decimal_point(raw: str, expected: str) -> None:
    assert parse_number(raw, decimal_comma=False) == Decimal(expected)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.234,50", "1234.50"),
        ("1.234.567,89", "1234567.89"),
        ("€ 980,00", "980.00"),
        ("12,5 Stk", "12.5"),
        ("1.000", "1000"),
        ("-3,10", "-3.10"),
    ],
)
def test_parse_number_decimal_comma(raw: str, expected: str) -> None:
    assert parse_number(raw, decimal_comma=True) == Decimal(expected)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "abc",
        "N/A",
        "12,34.5,6",  # decimal separator inside groups
        "1.2.3",  # two decimal points
        "1,23,4567.00",  # invalid grouping
        "12,3456.00",  # invalid grouping
        "1.23456",  # more than 4 decimal places
        "1-2",
        "--",
    ],
)
def test_parse_number_rejects_ambiguous_or_invalid(raw: str) -> None:
    assert parse_number(raw, decimal_comma=False) is None


def test_decimal_comma_detection() -> None:
    assert detect_decimal_comma(["1.234,50", "19,00", "12"])
    assert detect_decimal_comma(["1.234.567"])
    assert not detect_decimal_comma(["1,234.50", "19.00", "12"])
    assert not detect_decimal_comma(["12,34,567.89"])
    assert not detect_decimal_comma([])


@given(
    value=st.decimals(
        min_value=Decimal("-99999999.99"), max_value=Decimal("99999999.99"), places=2
    ),
    style=st.sampled_from(list(NumberStyle)),
)
def test_every_generator_number_style_round_trips(value: Decimal, style: NumberStyle) -> None:
    printed = fmt_amount(value, style)
    decimal_comma = style is NumberStyle.EUROPEAN
    assert parse_number(printed, decimal_comma=decimal_comma) == value


@given(
    value=st.decimals(min_value=Decimal("0"), max_value=Decimal("99999"), places=2),
    style=st.sampled_from(list(NumberStyle)),
)
def test_quantities_round_trip(value: Decimal, style: NumberStyle) -> None:
    printed = fmt_qty(value, style)
    assert parse_number(printed, decimal_comma=style is NumberStyle.EUROPEAN) == value


@given(
    day=st.dates(min_value=date(2000, 1, 1), max_value=date(2099, 12, 31)),
    style=st.sampled_from(list(DateStyle)),
)
def test_every_generator_date_style_round_trips(day: date, style: DateStyle) -> None:
    assert parse_date(fmt_date(day, style)) == day


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2026-12-18", date(2026, 12, 18)),
        ("18/12/2026", date(2026, 12, 18)),
        ("05/04/2026", date(2026, 4, 5)),  # day-first by default
        ("12/25/2026", date(2026, 12, 25)),  # month-first only when day-first is impossible
        ("18-12-26", date(2026, 12, 18)),
        ("18.12.2026", date(2026, 12, 18)),
        ("18-Dec-2026", date(2026, 12, 18)),
        ("18 December 2026", date(2026, 12, 18)),
        ("18. Dezember 2026", date(2026, 12, 18)),
        ("3. März 2026", date(2026, 3, 3)),
        ("December 18, 2026", date(2026, 12, 18)),
        ("Dec 1st, 2026", date(2026, 12, 1)),
        ("  18 / 12 / 2026 ".replace(" ", ""), date(2026, 12, 18)),
    ],
)
def test_parse_date(raw: str, expected: date) -> None:
    assert parse_date(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "tomorrow",
        "31/02/2026",
        "13/13/2026",
        "2026-13-01",
        "18-Foo-2026",
        "01/01/1999",
        "1/1/2101",
    ],
)
def test_parse_date_rejects_invalid(raw: str) -> None:
    assert parse_date(raw) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("INR", "INR"),
        ("₹", "INR"),
        ("Rs.", "INR"),
        ("Indian Rupees", "INR"),
        ("USD", "USD"),
        ("US$", "USD"),
        ("$", "USD"),
        ("€", "EUR"),
        ("Euro", "EUR"),
        ("GBP", "GBP"),
        ("£", "GBP"),
        ("Currency: CHF", "CHF"),
        ("Total Due (EUR)", "EUR"),
    ],
)
def test_parse_currency(raw: str, expected: str) -> None:
    assert parse_currency(raw) == expected


@pytest.mark.parametrize("raw", ["", "XYZ", "USD/INR", "try again", "dollars or euros"])
def test_parse_currency_unknown_or_ambiguous(raw: str) -> None:
    assert parse_currency(raw) is None
