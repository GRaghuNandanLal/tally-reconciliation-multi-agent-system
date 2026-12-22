"""Measure how reliably photos and scans are read (see ``evaluation/ocr.py``).

    uv run python scripts/generate_data.py --what eval
    uv run python scripts/run_ocr_eval.py

Needs Tesseract (``--ocr-command`` if it is not on PATH). No language model, no cost.
Reported separately from the main evaluation, which covers PDFs with real text.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

from datagen.build import GRN_FILE, INVOICE_FILE, PO_FILE, TRUTH_FILE
from evaluation.ocr import KINDS, NUMBERS, PageScore, score_page
from tally_recon.documents.base import DocumentLimits
from tally_recon.schemas.ground_truth import GroundTruthSet

ROOT = Path(__file__).resolve().parents[1]
FILES = {"purchase_order": PO_FILE, "invoice": INVOICE_FILE, "goods_receipt": GRN_FILE}


def _score(job: tuple[Path, str, str], limits: DocumentLimits) -> PageScore:
    folder, document, kind = job
    truth = GroundTruthSet.model_validate_json((folder / TRUTH_FILE).read_bytes())
    return score_page(folder / FILES[document], truth, document, kind, truth.seed, limits)


def summarise(scores: list[PageScore]) -> dict[str, Any]:
    read = [s for s in scores if s.refused is None]
    found: Counter[str] = sum((s.found for s in read), Counter())
    asked: Counter[str] = sum((s.asked for s in read), Counter())

    def share(keys: set[str]) -> dict[str, Any]:
        hit, total = sum(found[k] for k in keys), sum(asked[k] for k in keys)
        return {"read": hit, "of": total, "rate": round(hit / total, 4) if total else None}

    confidence = sorted(s.confidence for s in read)
    return {
        "pages": len(scores),
        "refused": dict(sorted(Counter(s.refused for s in scores if s.refused).items())),
        "values": share(set(asked)),
        "amounts_and_quantities": share(set(asked) & NUMBERS),
        "pages_with_every_value": sum(not s.missed for s in read),
        "confidence_min": confidence[0] if confidence else None,
        "confidence_median": confidence[len(confidence) // 2] if confidence else None,
        "by_field": {k: share({k}) for k in sorted(asked)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "eval")
    parser.add_argument("--limit", type=int, help="only the first N sets")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--ocr-command", default="tesseract")
    parser.add_argument("--out", type=Path, help="write ocr_results.json to this folder")
    parser.add_argument("--show-missed", type=int, default=0, metavar="N")
    args = parser.parse_args()

    folders = sorted(p.parent for p in args.data.glob(f"*/{TRUTH_FILE}"))[: args.limit]
    if not folders:
        parser.error(f"no sets in {args.data}; run: scripts/generate_data.py --what eval")
    limits = DocumentLimits(5 * 1024 * 1024, 10, 60_000, ocr_command=args.ocr_command)
    jobs = [(f, d, k) for k in KINDS for f in folders for d in FILES if (f / FILES[d]).exists()]
    with ProcessPoolExecutor(args.jobs) as pool:
        scores = list(pool.map(partial(_score, limits=limits), jobs, chunksize=2))

    version = subprocess.run(  # noqa: S603 - the operator's own command
        [args.ocr_command, "--version"], capture_output=True, text=True, check=True
    ).stdout.split("\n", 1)[0]
    report = {
        "engine": version,
        "sets": len(folders),
        "results": {k: summarise([s for s in scores if s.kind == k]) for k in KINDS},
    }
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "ocr_results.json").write_text(json.dumps(report, indent=2) + "\n")
    for kind, r in report["results"].items():  # type: ignore[attr-defined]
        print(f"{kind}: {json.dumps({k: v for k, v in r.items() if k != 'by_field'})}")
        weak = {k: v["rate"] for k, v in r["by_field"].items() if v["rate"] < 0.99}
        print(f"  below 99%: {weak}")
    for s in [s for s in scores if s.missed or s.refused][: args.show_missed]:
        print(s.kind, s.set_id, s.document, s.refused or s.confidence, s.missed[:8])


if __name__ == "__main__":
    main()
