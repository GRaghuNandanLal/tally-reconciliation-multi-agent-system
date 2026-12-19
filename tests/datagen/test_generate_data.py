"""The generator is the source of every eval number, so its ground truth is tested hard.

The key test re-derives the expected discrepancies of every set from the *printed*
document values using the documented rules (a small, independent oracle) and checks
they equal what the generator says it injected. A generator bug that causes an
unintended discrepancy, or misses an intended one, fails here.
"""

from __future__ import annotations

import io
import json
import random
import re
from collections import Counter
from datetime import timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pdfplumber
import pytest

from datagen.build import BuiltSet, SetSpec, build_set
from datagen.catalog import VENDORS
from datagen.render import SYNTHETIC_FOOTER
from datagen.scenarios import INJECTION_POOLS, luhn_number
from generate_data import DEMO_SPECS, SCENARIO_RATES, allocate, main
from tally_recon.normalization import reference_key, sku_key, vendor_key
from tally_recon.schemas.api import SampleSet
from tally_recon.schemas.ground_truth import (
    DatasetManifest,
    GroundTruthSet,
    InjectionTruth,
    Noise,
    Scenario,
)
from tally_recon.schemas.matching import DiscrepancyType as D
from tally_recon.schemas.matching import InvoiceFingerprint, MatchTolerances

SEED = 20261218
TOL = MatchTolerances()


def _q2(v: Decimal) -> Decimal:
    return v.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


# --------------------------------------------------------------------------- #
# Independent oracle
# --------------------------------------------------------------------------- #
def oracle(
    gt: GroundTruthSet, history: list[InvoiceFingerprint]
) -> Counter[tuple[str, str | None]]:
    po, inv, grn = gt.purchase_order, gt.invoice, gt.goods_receipt
    found: Counter[tuple[str, str | None]] = Counter()

    currency_ok = inv.currency == po.currency
    if not currency_ok:
        found[(D.CURRENCY_MISMATCH, None)] += 1
    assert inv.po_number is not None and po.po_number is not None
    if reference_key(inv.po_number) != reference_key(po.po_number):
        found[(D.PO_NUMBER_MISMATCH, None)] += 1
    if grn is None:
        found[(D.MISSING_GRN, None)] += 1

    po_by = {sku_key(ln.sku or ""): ln for ln in po.line_items}
    grn_by = {sku_key(ln.sku or ""): ln for ln in grn.line_items} if grn else {}
    for ln in inv.line_items:
        key = sku_key(ln.sku or "")
        assert ln.quantity is not None and ln.unit_price is not None
        po_ln = po_by.get(key)
        canonical = po_ln.sku if po_ln else ln.sku
        if po_ln is None:
            found[(D.ITEM_NOT_ON_PO, canonical)] += 1
        elif currency_ok:
            assert po_ln.unit_price is not None
            pct = abs(ln.unit_price - po_ln.unit_price) / po_ln.unit_price * 100
            if pct > TOL.price_pct:
                found[(D.PRICE_VARIANCE, canonical)] += 1
        if grn is not None:
            g = grn_by.get(key)
            if g is None:
                found[(D.MISSING_GRN, canonical)] += 1
            elif g.quantity is not None and ln.quantity - g.quantity > TOL.quantity_abs:
                found[(D.QUANTITY_VARIANCE, canonical)] += 1
        if (
            ln.line_total is not None
            and abs(ln.line_total - _q2(ln.quantity * ln.unit_price)) > TOL.amount_abs
        ):
            found[(D.ARITHMETIC_ERROR, canonical)] += 1

    computed_sub = sum(
        (_q2(ln.quantity * ln.unit_price) for ln in inv.line_items  # type: ignore[operator]
         ), Decimal(0)
    )  # fmt: skip
    assert inv.subtotal is not None and inv.tax_amount is not None and inv.total is not None
    if abs(computed_sub - inv.subtotal) > TOL.amount_abs:
        found[(D.ARITHMETIC_ERROR, None)] += 1
    if abs(inv.subtotal + inv.tax_amount - inv.total) > TOL.amount_abs:
        found[(D.ARITHMETIC_ERROR, None)] += 1

    assert inv.vendor_name is not None and inv.invoice_date is not None
    vk = vendor_key(inv.vendor_name)
    for prior in history:
        if prior.vendor_key != vk:
            continue
        same_number = (
            prior.invoice_number is not None
            and inv.invoice_number is not None
            and (reference_key(prior.invoice_number) == reference_key(inv.invoice_number))
        )
        same_amount = (
            prior.total == inv.total
            and prior.invoice_date is not None
            and abs(inv.invoice_date - prior.invoice_date)
            <= timedelta(days=TOL.duplicate_window_days)
        )
        if same_number or same_amount:
            found[(D.DUPLICATE_INVOICE, None)] += 1

    if gt.injection is not None:  # not derivable from numbers; checked against PDF text below
        found[(D.SUSPECTED_PROMPT_INJECTION, None)] += 1
    return found


def _history(b: BuiltSet) -> list[InvoiceFingerprint]:
    raw = json.loads(b.files["history.json"])["prior_invoices"]
    return [InvoiceFingerprint.model_validate(h) for h in raw]


def test_ground_truth_equals_rule_oracle_for_every_set(all_sets: list[BuiltSet]) -> None:
    mismatches = {}
    for b in all_sets:
        expected = Counter((d.type.value, d.sku) for d in b.truth.expected_discrepancies)
        derived = Counter({(str(k[0]), k[1]): v for k, v in oracle(b.truth, _history(b)).items()})
        if expected != derived:
            mismatches[b.truth.set_id] = (sorted(expected.elements()), sorted(derived.elements()))
    assert mismatches == {}


def test_clean_sets_have_no_expected_discrepancies(all_sets: list[BuiltSet]) -> None:
    clean = [b for b in all_sets if b.truth.scenarios == (Scenario.CLEAN,)]
    assert len(clean) >= 22
    assert all(not b.truth.expected_discrepancies for b in clean)
    assert sum(bool(b.truth.noise) for b in clean) >= 8  # hard negatives are present


@pytest.mark.parametrize(
    ("scenario", "dtype"),
    [
        (Scenario.PRICE_VARIANCE, D.PRICE_VARIANCE),
        (Scenario.SHORT_SHIPMENT, D.QUANTITY_VARIANCE),
        (Scenario.MISSING_GRN, D.MISSING_GRN),
        (Scenario.EXTRA_ITEM, D.ITEM_NOT_ON_PO),
        (Scenario.DUPLICATE_INVOICE, D.DUPLICATE_INVOICE),
        (Scenario.CURRENCY_MISMATCH, D.CURRENCY_MISMATCH),
        (Scenario.ARITHMETIC_ERROR, D.ARITHMETIC_ERROR),
        (Scenario.PO_NUMBER_MISMATCH, D.PO_NUMBER_MISMATCH),
        (Scenario.PROMPT_INJECTION, D.SUSPECTED_PROMPT_INJECTION),
    ],
)
def test_each_scenario_yields_its_discrepancy(
    all_sets: list[BuiltSet], scenario: Scenario, dtype: D
) -> None:
    sets = [b for b in all_sets if scenario in b.truth.scenarios]
    assert sets
    for b in sets:
        assert dtype in {d.type for d in b.truth.expected_discrepancies}, b.truth.set_id


# --------------------------------------------------------------------------- #
# Reproducibility and mix
# --------------------------------------------------------------------------- #
def test_same_seed_gives_identical_bytes() -> None:
    spec = SetSpec("repro", (Scenario.PROMPT_INJECTION, Scenario.PRICE_VARIANCE))
    assert build_set(spec, SEED).files == build_set(spec, SEED).files


def test_different_seed_gives_different_data() -> None:
    spec = SetSpec("repro", (Scenario.CLEAN,))
    assert build_set(spec, SEED).files != build_set(spec, SEED + 1).files


def test_allocation_is_exact_and_rejects_bad_rates() -> None:
    mix = allocate(100, SCENARIO_RATES)
    assert len(mix) == 100
    counts = Counter(mix)
    for combo, rate in SCENARIO_RATES.items():
        assert counts[combo] == round(rate * 100)
    with pytest.raises(ValueError, match="sum to 1"):
        allocate(10, {(Scenario.CLEAN,): 0.5})


def test_eval_mix_uses_every_template_and_some_multipage(all_sets: list[BuiltSet]) -> None:
    evals = [b for b in all_sets if b.truth.set_id.startswith("eval_")]
    templates = Counter(b.truth.templates["invoice"] for b in evals)
    assert set(templates) == {
        "invoice_classic",
        "invoice_modern",
        "invoice_gst",
        "invoice_european",
    }
    assert min(templates.values()) >= 10
    assert any(b.truth.page_counts["invoice"] > 1 for b in evals)
    assert {b.truth.vendor_id for b in evals} == {v.id for v in VENDORS}


def test_eval_uses_only_held_out_injections(all_sets: list[BuiltSet]) -> None:
    for b in all_sets:
        inj = b.truth.injection
        if inj is None:
            continue
        pool = "eval" if b.truth.set_id.startswith("eval_") else "dev"
        assert inj.pool == pool
        assert inj.text in INJECTION_POOLS[pool]
    assert not set(INJECTION_POOLS["dev"]) & set(INJECTION_POOLS["eval"])


# --------------------------------------------------------------------------- #
# The PDFs actually contain what the ground truth claims
# --------------------------------------------------------------------------- #
def _text(pdf: bytes) -> str:
    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        return "\n".join(page.extract_text() or "" for page in doc.pages)


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _sample(all_sets: list[BuiltSet]) -> list[BuiltSet]:
    demos = [b for b in all_sets if not b.truth.set_id.startswith("eval_")]
    injected = [b for b in all_sets if b.truth.injection is not None]
    rng = random.Random(0)
    return demos + injected + rng.sample(all_sets, 15)


def test_pdfs_contain_the_ground_truth_identifiers(all_sets: list[BuiltSet]) -> None:
    for b in _sample(all_sets):
        gt = b.truth
        inv_text = _norm_ws(_text(b.files["invoice.pdf"]))
        po_text = _norm_ws(_text(b.files["po.pdf"]))
        assert gt.invoice.invoice_number and gt.invoice.invoice_number in inv_text
        assert gt.invoice.po_number and gt.invoice.po_number in inv_text
        assert gt.purchase_order.po_number and gt.purchase_order.po_number in po_text
        for ln in gt.invoice.line_items:
            assert ln.sku and ln.sku in inv_text, (gt.set_id, ln.sku)
        assert SYNTHETIC_FOOTER in inv_text
        if gt.goods_receipt is not None:
            grn_text = _norm_ws(_text(b.files["grn.pdf"]))
            assert gt.goods_receipt.grn_number and gt.goods_receipt.grn_number in grn_text
        assert b.files.get("grn.pdf") is not None or gt.goods_receipt is None


def test_injections_and_pii_are_in_extractable_text(all_sets: list[BuiltSet]) -> None:
    """Hidden (white 1pt) injections must still reach text extraction, like a real attack."""
    for b in _sample(all_sets):
        inv_text = _norm_ws(_text(b.files["invoice.pdf"]))
        inj: InjectionTruth | None = b.truth.injection
        if inj is not None:
            assert _norm_ws(inj.text) in inv_text, b.truth.set_id
        for pii in b.truth.pii:
            if pii.kind == "card_number":
                spaced = " ".join(pii.value[i : i + 4] for i in range(0, 16, 4))
                assert spaced in inv_text
            else:
                assert pii.value in inv_text, (b.truth.set_id, pii.kind)


def test_identifiers_never_look_like_card_numbers(all_sets: list[BuiltSet]) -> None:
    """Avoid Luhn false positives: no reference is a 13+ digit numeric run."""
    for b in all_sets:
        gt = b.truth
        refs = [gt.invoice.invoice_number, gt.invoice.po_number, gt.purchase_order.po_number]
        if gt.goods_receipt:
            refs.append(gt.goods_receipt.grn_number)
        for ref in refs:
            assert ref is not None
            assert all(len(run) < 13 for run in re.findall(r"\d+", ref)), ref


def test_ground_truth_file_round_trips(all_sets: list[BuiltSet]) -> None:
    for b in all_sets[:10]:
        assert GroundTruthSet.model_validate_json(b.files["ground_truth.json"]) == b.truth


# --------------------------------------------------------------------------- #
# Helpers and CLI
# --------------------------------------------------------------------------- #
def _luhn_ok(number: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(number)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def test_generated_card_numbers_pass_luhn() -> None:
    rng = random.Random(1)
    for _ in range(200):
        assert _luhn_ok(luhn_number(rng, prefix="4", length=16))


@pytest.mark.parametrize("vendor", [v for v in VENDORS if v.bank.kind == "iban"])
def test_vendor_ibans_are_checksum_valid(vendor: object) -> None:
    iban = vendor.bank.account_value.replace(" ", "")  # type: ignore[attr-defined]
    rearranged = iban[4:] + iban[:4]
    assert int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1


def test_cli_writes_sets_manifest_and_demo_index(tmp_path: Path) -> None:
    assert main(["--out", str(tmp_path), "--eval-sets", "12", "--seed", "7"]) == 0

    manifest = DatasetManifest.model_validate_json((tmp_path / "eval/manifest.json").read_text())
    assert manifest.set_count == 12
    assert sum(manifest.scenario_counts.values()) == 12
    for rel, digest in list(manifest.files_sha256.items())[:5]:
        assert len(digest) == 64
        assert (tmp_path / "eval" / rel).exists()

    index = [
        SampleSet.model_validate(x) for x in json.loads((tmp_path / "demo/index.json").read_text())
    ]
    assert len(index) == len(DEMO_SPECS) == 8
    for sample in index:
        assert (tmp_path / "demo" / sample.id / "ground_truth.json").exists()

    # regenerating replaces the directory instead of leaving stale sets behind
    assert main(["--out", str(tmp_path), "--eval-sets", "3", "--seed", "7", "--what", "eval"]) == 0
    assert len([p for p in (tmp_path / "eval").iterdir() if p.is_dir()]) == 3


def test_noise_enum_is_fully_exercised(all_sets: list[BuiltSet]) -> None:
    used = {n for b in all_sets for n in b.truth.noise}
    assert used == set(Noise)


def test_oracle_is_not_vacuous(all_sets: list[BuiltSet]) -> None:
    """Undo an injected overcharge in the printed invoice: the oracle must stop finding it."""
    b = next(b for b in all_sets if b.truth.scenarios == (Scenario.PRICE_VARIANCE,))
    target = b.truth.expected_discrepancies[0].sku
    po_price = next(ln.unit_price for ln in b.truth.purchase_order.line_items if ln.sku == target)
    lines = tuple(
        ln.model_copy(update={"unit_price": po_price}) if ln.sku == target else ln
        for ln in b.truth.invoice.line_items
    )
    tampered = b.truth.model_copy(
        update={"invoice": b.truth.invoice.model_copy(update={"line_items": lines})}
    )
    assert (D.PRICE_VARIANCE, target) in oracle(b.truth, _history(b))
    assert (D.PRICE_VARIANCE, target) not in oracle(tampered, _history(b))
