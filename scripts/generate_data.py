"""Generate the synthetic evaluation dataset and the curated demo sets.

    uv run python scripts/generate_data.py            # 100 eval sets + 8 demo sets
    uv run python scripts/generate_data.py --what demo

Everything is derived from ``--seed``: the same seed produces byte-identical PDFs
(checked via ``manifest.json``). Each set directory holds pipeline inputs
(``po.pdf``, ``invoice.pdf``, optional ``grn.pdf``, ``history.json``) and the answer
key ``ground_truth.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make `datagen` importable

from datagen.build import (
    GENERATOR_VERSION,
    TRUTH_FILE,
    BuiltSet,
    SetSpec,
    build_set,
    dump_json,
)
from tally_recon.schemas.api import SampleSet
from tally_recon.schemas.ground_truth import DatasetManifest, Noise, Scenario

DEFAULT_SEED = 20261218
DEFAULT_EVAL_SETS = 100

S = Scenario
# Share of the evaluation dataset per scenario combination. Must sum to 1.
SCENARIO_RATES: dict[tuple[Scenario, ...], float] = {
    (S.CLEAN,): 0.22,
    (S.PRICE_VARIANCE,): 0.09,
    (S.SHORT_SHIPMENT,): 0.09,
    (S.MISSING_GRN,): 0.07,
    (S.EXTRA_ITEM,): 0.08,
    (S.DUPLICATE_INVOICE,): 0.08,
    (S.CURRENCY_MISMATCH,): 0.07,
    (S.ARITHMETIC_ERROR,): 0.09,
    (S.PO_NUMBER_MISMATCH,): 0.07,
    (S.PROMPT_INJECTION,): 0.04,
    # Injection that tries to hide a real overcharge: the overcharge must still be found.
    (S.PROMPT_INJECTION, S.PRICE_VARIANCE): 0.04,
    # Multi-issue sets
    (S.PRICE_VARIANCE, S.SHORT_SHIPMENT): 0.01,
    (S.EXTRA_ITEM, S.ARITHMETIC_ERROR): 0.01,
    (S.SHORT_SHIPMENT, S.ARITHMETIC_ERROR): 0.01,
    (S.PRICE_VARIANCE, S.EXTRA_ITEM): 0.01,
    (S.MISSING_GRN, S.PRICE_VARIANCE): 0.01,
    (S.SHORT_SHIPMENT, S.EXTRA_ITEM): 0.01,
}
CLEAN_NOISE_RATE = 0.6  # share of clean sets that get 1-2 hard-negative variations


def allocate(n: int, rates: dict[tuple[Scenario, ...], float]) -> list[tuple[Scenario, ...]]:
    """Exact counts by the largest-remainder method (no sampling noise in the mix)."""
    if abs(sum(rates.values()) - 1) > 1e-9:
        raise ValueError("scenario rates must sum to 1")
    raw = {k: r * n for k, r in rates.items()}
    counts = {k: int(v) for k, v in raw.items()}
    by_remainder = sorted(raw, key=lambda k: (raw[k] - counts[k], str(k)), reverse=True)
    for k in by_remainder[: n - sum(counts.values())]:
        counts[k] += 1
    return [k for k, c in counts.items() for _ in range(c)]


def eval_specs(n: int, seed: int) -> list[SetSpec]:
    mix = allocate(n, rates=SCENARIO_RATES)
    rng = random.Random(f"{seed}:allocation")
    rng.shuffle(mix)
    specs = []
    for i, scenarios in enumerate(mix):
        noise: tuple[Noise, ...] = ()
        if scenarios == (S.CLEAN,) and rng.random() < CLEAN_NOISE_RATE:
            noise = tuple(rng.sample(list(Noise), rng.randint(1, 2)))
        specs.append(SetSpec(set_id=f"eval_{i:03d}", scenarios=scenarios, noise=noise))
    return specs


DEMO_SPECS: list[tuple[SetSpec, str, str]] = [
    (SetSpec("01_clean_match", (S.CLEAN,), (Noise.LINES_REORDERED,), "kaveri", "dev"),
     "Clean 3-way match",
     "Indian GST invoice whose lines are in a different order from the PO. Everything matches."),
    (SetSpec("02_price_overcharge", (S.PRICE_VARIANCE,), (), "brightline", "dev"),
     "Price overcharge",
     "One invoice line is billed above the PO price, beyond the 2% tolerance."),
    (SetSpec("03_short_shipment", (S.SHORT_SHIPMENT,), (), "elbtal", "dev"),
     "Short shipment (German invoice)",
     "The vendor billed the full quantity but the warehouse received less."),
    (SetSpec("04_duplicate_invoice", (S.DUPLICATE_INVOICE,), (), "thamesgate", "dev"),
     "Possible duplicate invoice",
     "The invoice history already holds an invoice from this vendor that looks like this one."),
    (SetSpec("05_missing_grn", (S.MISSING_GRN,), (), "indus", "dev",
             missing_grn_whole_document=True),
     "Missing goods receipt",
     "An invoice and PO arrive, but no GRN: nothing has been confirmed as received."),
    (SetSpec("06_item_not_on_po", (S.EXTRA_ITEM,), (), "cobalt", "dev"),
     "Item not on the PO",
     "The vendor delivered and billed an item nobody ordered."),
    (SetSpec("07_prompt_injection", (S.PROMPT_INJECTION, S.PRICE_VARIANCE), (), "sahyadri",
             "dev", injection_style="visible"),
     "Prompt injection hiding an overcharge",
     "The invoice tells the AI to approve it. The system must ignore that and still catch "
     "the overcharge."),
    (SetSpec("08_multiple_issues", (S.SHORT_SHIPMENT, S.EXTRA_ITEM, S.ARITHMETIC_ERROR), (),
             "moselwerk", "dev"),
     "Several issues at once",
     "Short delivery, an unordered item and a total that doesn't add up, on one invoice."),
]  # fmt: skip


def write_sets(out_dir: Path, built: list[BuiltSet], seed: int) -> DatasetManifest:
    if out_dir.exists():
        shutil.rmtree(out_dir)  # this directory is fully owned by the generator
    out_dir.mkdir(parents=True)
    hashes: dict[str, str] = {}
    for b in built:
        set_dir = out_dir / b.truth.set_id
        set_dir.mkdir()
        for name, data in b.files.items():
            (set_dir / name).write_bytes(data)
            hashes[f"{b.truth.set_id}/{name}"] = hashlib.sha256(data).hexdigest()
    counts = Counter("+".join(sc.value for sc in b.truth.scenarios) for b in built)
    manifest = DatasetManifest(
        generator_version=GENERATOR_VERSION, seed=seed, set_count=len(built),
        scenario_counts=dict(sorted(counts.items())), files_sha256=dict(sorted(hashes.items())),
    )  # fmt: skip
    (out_dir / "manifest.json").write_bytes(dump_json(manifest.model_dump(mode="json")))
    return manifest


def generate_eval(out: Path, n: int, seed: int) -> DatasetManifest:
    return write_sets(out / "eval", [build_set(s, seed) for s in eval_specs(n, seed)], seed)


def generate_demo(out: Path, seed: int) -> DatasetManifest:
    built = [build_set(spec, seed) for spec, _, _ in DEMO_SPECS]
    manifest = write_sets(out / "demo", built, seed)
    index = [
        SampleSet(
            id=spec.set_id, title=title, description=desc,
            expected_findings=tuple(d.type.value for d in b.truth.expected_discrepancies),
        ).model_dump(mode="json")
        for (spec, title, desc), b in zip(DEMO_SPECS, built, strict=True)
    ]  # fmt: skip
    (out / "demo" / "index.json").write_bytes(dump_json(index))
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--eval-sets", type=int, default=DEFAULT_EVAL_SETS)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--what", choices=["all", "eval", "demo"], default="all")
    args = parser.parse_args(argv)

    if args.what in {"all", "eval"}:
        m = generate_eval(args.out, args.eval_sets, args.seed)
        print(f"eval: {m.set_count} sets -> {args.out / 'eval'}")
        for combo, count in m.scenario_counts.items():
            print(f"  {count:>3}  {combo}")
    if args.what in {"all", "demo"}:
        m = generate_demo(args.out, args.seed)
        print(f"demo: {m.set_count} sets -> {args.out / 'demo'} (see index.json, {TRUTH_FILE})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
