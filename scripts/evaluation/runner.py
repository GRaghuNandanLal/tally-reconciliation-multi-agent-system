"""Run evaluation sets through the real application stack.

Each set gets its own runtime on its own copy of a migrated SQLite database, so sets
cannot affect one another; invoice history comes from the set's ``history.json``, the
same way a demo sample gets its history. The graph, agents, verifier and resilience
wrapper are the ones the web app runs. A run stops where a person would take over (the
approval gate): the evaluation makes no review decisions and drafts no emails.

Modes
-----
``offline``
    The model is the offline oracle (``datagen.offline``): extraction returns the ground
    truth formatted exactly as printed, and analyses restate the matcher's facts. No API
    key, deterministic, free. It measures everything that is *not* the model: PDF intake,
    redaction, injection screening, parsing and normalization of every locale, matching
    and the verification flow. Field accuracy here tests parsing only.
``live``
    The configured OpenAI model behind the production resilience wrapper (timeouts,
    retries, circuit breaker, fallback model, per-run token budget, daily spend cap).
    Every metric then describes the whole system.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from alembic import command
from alembic.config import Config

from datagen.offline import OFFLINE_MODEL, OfflineDemoLLM
from evaluation.dataset import EvalSet
from evaluation.scoring import SetOutcome
from tally_recon.config import Settings, load_settings
from tally_recon.llm.base import StructuredLLM
from tally_recon.llm.budget import MemorySpendLedger
from tally_recon.llm.client import create_llm
from tally_recon.llm.provider import ChatProvider
from tally_recon.runtime import open_runtime
from tally_recon.samples import Sample, SampleLibrary
from tally_recon.schemas.api import SampleSet

ROOT = Path(__file__).resolve().parents[2]
Mode = Literal["offline", "live"]
Progress = Callable[[int, SetOutcome], None]


def migrate(path: Path) -> None:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", sqlite_url(path))
    command.upgrade(cfg, "head")


def sqlite_url(path: Path) -> str:
    return f"sqlite+aiosqlite:///{path}"


@dataclass(frozen=True)
class Harness:
    mode: Mode
    workdir: Path
    """Scratch space for the per-set databases; the caller owns and removes it."""
    template: Path
    shared_llm: StructuredLLM | None
    """Live mode: one model stack for every set, so the daily spend cap spans the run."""

    @classmethod
    def create(cls, mode: Mode, workdir: Path, *, provider: ChatProvider | None = None) -> Harness:
        """Synchronous, and must run outside an event loop (Alembic starts its own).

        ``provider`` replaces only the HTTP client under the live stack (tests)."""
        template = workdir / "template.db"
        migrate(template)
        llm: StructuredLLM | None = None
        if mode == "live":
            settings = cls._settings(mode, template)
            llm = create_llm(settings, ledger=MemorySpendLedger(), provider=provider)
        return cls(mode, workdir, template, llm)

    @property
    def model_name(self) -> str:
        if self.shared_llm is None:
            return OFFLINE_MODEL
        name = getattr(self.shared_llm, "model_name", None)
        return name if isinstance(name, str) else type(self.shared_llm).__name__

    @staticmethod
    def _settings(mode: Mode, db: Path) -> Settings:
        overrides: dict[str, object] = {
            "database_url": sqlite_url(db),
            "replay_pacing_s": 0,
            "db_connect_retries": 1,
        }
        if mode == "offline":
            return load_settings(_env_file=None, llm_provider="mock", **overrides)
        return load_settings(**overrides)

    def _llm_for(self, eval_set: EvalSet) -> StructuredLLM:
        if self.shared_llm is not None:
            return self.shared_llm
        # The oracle is the one place the answer key is used during a run: it stands in
        # for a perfect model. The pipeline itself only ever sees the uploads.
        return OfflineDemoLLM(eval_set.truth)

    async def run_one(self, index: int, eval_set: EvalSet) -> SetOutcome:
        db = self.workdir / f"set-{index:04d}.db"
        shutil.copyfile(self.template, db)
        info = SampleSet(
            id=eval_set.set_id, title=eval_set.set_id, description="evaluation set",
            expected_findings=(),
        )  # fmt: skip
        library = SampleLibrary({eval_set.set_id: Sample(info, eval_set.uploads, eval_set.history)})
        try:
            settings = self._settings(self.mode, db)
            async with open_runtime(settings, llm=self._llm_for(eval_set), samples=library) as rt:
                submitted = await rt.service.submit(eval_set.uploads, sample=True)
                started = time.perf_counter()
                status = await rt.service.execute(
                    submitted.run_id, eval_set.uploads, sample_id=eval_set.set_id
                )
                latency = time.perf_counter() - started
                state = await rt.service.snapshot(submitted.run_id)
        finally:
            db.unlink(missing_ok=True)
        return SetOutcome(eval_set, status, state, latency)

    async def run_all(
        self, sets: Sequence[EvalSet], progress: Progress | None = None
    ) -> list[SetOutcome]:
        """Sequentially, so each latency is one run's own and not a share of a crowd."""
        outcomes: list[SetOutcome] = []
        for index, eval_set in enumerate(sets):
            outcome = await self.run_one(index, eval_set)
            outcomes.append(outcome)
            if progress is not None:
                progress(index, outcome)
        return outcomes
