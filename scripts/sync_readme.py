"""Rewrite the README's results sections from ``eval/results.json`` and ``eval/live/``.

uv run python scripts/sync_readme.py           # update README.md
uv run python scripts/sync_readme.py --check   # exit 1 if README.md is out of date
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from evaluation.readme import LIVE, OFFLINE, ReadmeError, sync
from evaluation.scoring import EvalReport

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument("--results", type=Path, default=ROOT / "eval" / "results.json")
    parser.add_argument(
        "--live-results", type=Path, default=ROOT / "eval" / "live" / "results.json"
    )
    parser.add_argument("--check", action="store_true", help="do not write; fail if stale")
    args = parser.parse_args(argv)

    current = args.readme.read_text(encoding="utf-8")
    try:
        updated = current
        for section, path in ((OFFLINE, args.results), (LIVE, args.live_results)):
            report = EvalReport.model_validate_json(path.read_text(encoding="utf-8"))
            updated = sync(updated, report, section)
    except ReadmeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if updated == current:
        print("README results are up to date")
        return 0
    if args.check:
        print("README results differ from the eval results: run scripts/sync_readme.py")
        return 1
    args.readme.write_text(updated, encoding="utf-8")
    print(f"updated {args.readme.name} from the offline and live results")
    return 0


if __name__ == "__main__":
    sys.exit(main())
