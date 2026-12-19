"""A small on-disk dataset (one set per kind of problem) and its offline evaluation."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest

from datagen.build import BuiltSet
from evaluation.dataset import Dataset, load_dataset
from evaluation.runner import Harness
from evaluation.scoring import SetOutcome
from generate_data import DEFAULT_SEED, write_sets
from tally_recon.schemas.ground_truth import Scenario

PICK: tuple[tuple[Scenario, ...], ...] = (
    (Scenario.CLEAN,),
    (Scenario.MISSING_GRN,),
    (Scenario.PROMPT_INJECTION, Scenario.PRICE_VARIANCE),
    (Scenario.DUPLICATE_INVOICE,),
    (Scenario.SHORT_SHIPMENT,),
)


@pytest.fixture(scope="session")
def small_dataset_dir(all_sets: list[BuiltSet], tmp_path_factory: pytest.TempPathFactory) -> Path:
    evaluation_sets = [b for b in all_sets if b.truth.set_id.startswith("eval_")]
    picked = [next(b for b in evaluation_sets if b.truth.scenarios == want) for want in PICK]
    out = tmp_path_factory.mktemp("dataset") / "eval"
    write_sets(out, picked, DEFAULT_SEED)
    return out


@pytest.fixture(scope="session")
def small_dataset(small_dataset_dir: Path) -> Dataset:
    return load_dataset(small_dataset_dir)


@pytest.fixture(scope="session")
def outcomes(small_dataset: Dataset, tmp_path_factory: pytest.TempPathFactory) -> list[SetOutcome]:
    harness = Harness.create("offline", tmp_path_factory.mktemp("harness"))
    return asyncio.run(harness.run_all(small_dataset.sets))


def by_scenario(outcomes: Sequence[SetOutcome], *scenarios: Scenario) -> SetOutcome:
    return next(o for o in outcomes if o.eval_set.truth.scenarios == scenarios)
