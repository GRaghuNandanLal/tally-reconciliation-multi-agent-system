"""Evaluate the pipeline on the generated dataset and write eval/results.{json,md}.

    uv run python scripts/generate_data.py --what eval     # once; deterministic from the seed
    uv run python scripts/run_eval.py                      # offline oracle, no API key
    uv run python scripts/run_eval.py --mode live          # the configured OpenAI model
    uv run python scripts/run_eval.py --limit 10 --fail-under-f1 1.0 --out /tmp/eval  # CI

Every number in the README comes from the files this script writes. ``results.json``
holds no timestamps, so two offline runs on the same seed differ only in the
``performance`` block (wall-clock timings). Method and caveats: docs/evaluation.md.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make `datagen`, `evaluation` importable

from evaluation.dataset import Dataset, DatasetError, load_dataset
from evaluation.report import render
from evaluation.runner import Harness, Mode
from evaluation.scoring import EvalReport, Meta, SetOutcome, build_report, set_record
from tally_recon.errors import ConfigError
from tally_recon.logging import configure_logging
from tally_recon.schemas.matching import MatchTolerances
from tally_recon.service import PIPELINE_VERSION

ROOT = Path(__file__).resolve().parents[1]


def meta_for(dataset: Dataset, mode: Mode, model: str) -> Meta:
    tolerances = MatchTolerances()
    return Meta(
        mode=mode,
        model=model,
        seed=dataset.manifest.seed,
        generator_version=dataset.manifest.generator_version,
        pipeline_version=PIPELINE_VERSION,
        dataset_sha256=dataset.sha256,
        sets_in_dataset=dataset.manifest.set_count,
        sets_evaluated=len(dataset.sets),
        price_tolerance_pct=str(tolerances.price_pct),
        quantity_tolerance_abs=str(tolerances.quantity_abs),
    )


async def evaluate(dataset: Dataset, mode: Mode, *, quiet: bool = False) -> EvalReport:
    total = len(dataset.sets)

    def progress(index: int, outcome: SetOutcome) -> None:
        if quiet:
            return
        record = set_record(outcome)
        verdict = "ok" if not (record.missed or record.unexpected) else "WRONG"
        print(
            f"[{index + 1:>3}/{total}] {record.set_id:<12} {record.status:<18} "
            f"{outcome.latency_s:6.2f}s  {verdict}",
            file=sys.stderr,
        )

    with tempfile.TemporaryDirectory(prefix="tally-eval-") as tmp:
        harness = await asyncio.to_thread(Harness.create, mode, Path(tmp))
        outcomes = await harness.run_all(dataset.sets, progress)
        return build_report(meta_for(dataset, mode, harness.model_name), outcomes)


def write(report: EvalReport, out: Path) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out / "results.json", out / "results.md"
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render(report), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "eval")
    parser.add_argument("--out", type=Path, default=ROOT / "eval")
    parser.add_argument("--limit", type=int, default=None, help="evaluate the first N sets")
    parser.add_argument(
        "--fail-under-f1",
        type=float,
        default=None,
        help="exit 1 if finding F1 is below this, or if any run failed (CI gate)",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    mode: Mode = args.mode
    # Expected warnings (every injected set logs one) would bury the progress lines.
    configure_logging("ERROR", json=False)

    try:
        dataset = load_dataset(args.data_dir, limit=args.limit)
        report = asyncio.run(evaluate(dataset, mode, quiet=args.quiet))
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ConfigError as exc:  # live mode without a key, for instance
        print(f"{exc.code.value}: {exc.detail}", file=sys.stderr)
        return 2
    json_path, md_path = write(report, args.out)

    det = report.detection.overall
    print(
        f"{report.meta.sets_evaluated} sets ({mode}): F1 {det.f1}, precision "
        f"{det.precision.value}, recall {det.recall.value}, clean-set FP rate "
        f"{report.clean.false_positive_sets.value}, injection block rate "
        f"{report.injection.blocked.value} -> {json_path}, {md_path}"
    )
    if args.fail_under_f1 is not None:
        failed = report.run_status.get("failed", 0)
        if det.f1 is None or det.f1 < args.fail_under_f1 or failed:
            print(f"FAIL: F1 {det.f1} (minimum {args.fail_under_f1}), failed runs {failed}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
