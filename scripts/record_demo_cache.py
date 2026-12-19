"""Record the model responses that demo samples replay (decision D6).

    uv run python scripts/record_demo_cache.py            # offline oracle, no API key
    uv run python scripts/record_demo_cache.py --live     # the configured OpenAI model

Each sample runs through the real pipeline on a throwaway database; every review item
is approved so the vendor email is recorded too. Other reviewer choices change the
email prompt, so those emails come from the live model (or, with LLM_PROVIDER=mock, the
deterministic template). Output: one JSON file per sample in ``--out``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

from alembic import command
from alembic.config import Config

from datagen.offline import OFFLINE_MODEL, OfflineDemoLLM
from tally_recon.config import Settings, load_settings
from tally_recon.llm.base import StructuredLLM
from tally_recon.llm.budget import MemorySpendLedger
from tally_recon.llm.client import create_llm
from tally_recon.llm.replay import Cassette, RecordingLLM
from tally_recon.runtime import open_runtime
from tally_recon.schemas.ground_truth import GroundTruthSet
from tally_recon.schemas.review import DecisionInput, ReviewerChoice
from tally_recon.schemas.run import RunStatus

ROOT = Path(__file__).resolve().parents[1]


def migrate(url: str) -> None:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", url)
    command.upgrade(cfg, "head")


async def record_one(settings: Settings, sample_id: str, inner: StructuredLLM) -> Cassette:
    recorder = RecordingLLM(inner)
    async with open_runtime(settings, llm=recorder) as rt:
        sample = rt.samples.get(sample_id)
        submitted = await rt.service.submit(sample.uploads, sample=True)
        run_id = submitted.run_id
        status = await rt.service.execute(run_id, sample.uploads, sample_id=sample_id)
        if status is RunStatus.AWAITING_APPROVAL:
            for item in (await rt.service.get_state(run_id)).review_items:
                approve = DecisionInput(
                    discrepancy_id=item.discrepancy.id, choice=ReviewerChoice.APPROVE
                )
                await rt.service.record_decision(run_id, approve, reviewer="recorder")
            status = await rt.service.finalize(run_id)
        if status is not RunStatus.COMPLETED:
            raise SystemExit(f"{sample_id}: run ended {status.value}")
    return recorder.cassette(sample_id, recorder.model_name)


async def record_all(args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    index = json.loads((args.demo_dir / "index.json").read_text(encoding="utf-8"))
    for entry in index:
        sample_id = entry["id"]
        with tempfile.TemporaryDirectory() as tmp:
            url = f"sqlite+aiosqlite:///{Path(tmp) / 'record.db'}"
            await asyncio.to_thread(migrate, url)
            overrides = {"database_url": url, "demo_dir": args.demo_dir, "replay_pacing_s": 0}
            if args.live:
                settings = load_settings(**overrides)
                inner: StructuredLLM = create_llm(settings, ledger=MemorySpendLedger())
            else:
                settings = load_settings(_env_file=None, llm_provider="mock", **overrides)
                truth_path = args.demo_dir / sample_id / "ground_truth.json"
                inner = OfflineDemoLLM(GroundTruthSet.model_validate_json(truth_path.read_bytes()))
            cassette = await record_one(settings, sample_id, inner)
        path = args.out / f"{sample_id}.json"
        path.write_text(cassette.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(
            f"{sample_id}: {len(cassette.entries)} responses ({cassette.recorded_with}) -> {path}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument(
        "--live", action="store_true", help="record with the configured OpenAI model"
    )
    parser.add_argument("--demo-dir", type=Path, default=ROOT / "data" / "demo")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "demo_cache")
    args = parser.parse_args(argv)
    if not args.live:
        print(f"Recording with the offline oracle ({OFFLINE_MODEL}): not real model output.")
    asyncio.run(record_all(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
