from __future__ import annotations

import pytest

from tally_recon.normalization import reference_key, sku_key, vendor_key


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Kaveri Industrial Supplies Pvt. Ltd.", "KAVERI INDUSTRIAL SUPPLIES PVT LTD"),
        ("Kaveri Industrial Supplies Pvt. Ltd.", "Kaveri Industrial Supplies"),
        ("Elbtal Präzisionsteile GmbH", "Elbtal Prazisionsteile"),
        ("Cobalt Ridge Tooling Inc.", "cobalt ridge tooling, inc"),
    ],
)
def test_vendor_key_equates_formatting_variants(a: str, b: str) -> None:
    assert vendor_key(a) == vendor_key(b)


def test_vendor_key_keeps_distinct_vendors_distinct() -> None:
    assert vendor_key("Northfell Office & Lab Ltd") != vendor_key("Northfell Office Ltd")


def test_vendor_key_never_returns_empty_for_suffix_only_names() -> None:
    assert vendor_key("Company Ltd") == "company ltd"


@pytest.mark.parametrize("variant", ["FST-1001", "fst 1001", "FST1001", " fst-1001 "])
def test_sku_key_variants(variant: str) -> None:
    assert sku_key(variant) == "FST1001"


def test_reference_key_detects_transposed_digits() -> None:
    assert reference_key("PO-2026-48213") != reference_key("PO-2026-42813")
    assert reference_key("po 2026 48213") == reference_key("PO-2026-48213")
