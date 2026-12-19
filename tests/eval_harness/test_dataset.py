"""The harness only scores data that is byte-identical to what the seed produces, and
the pipeline only receives what a user would upload."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from evaluation.dataset import GENERATE_HINT, MANIFEST_FILE, DatasetError, load_dataset
from tally_recon.schemas.common import DocumentType


@pytest.fixture
def copy(small_dataset_dir: Path, tmp_path: Path) -> Path:
    target = tmp_path / "eval"
    shutil.copytree(small_dataset_dir, target)
    return target


def test_loads_every_set_in_id_order(small_dataset_dir: Path) -> None:
    dataset = load_dataset(small_dataset_dir)
    ids = [s.set_id for s in dataset.sets]
    assert ids == sorted(ids) and len(ids) == dataset.manifest.set_count == 5
    assert load_dataset(small_dataset_dir, limit=2).sets == dataset.sets[:2]


def test_the_pipeline_never_receives_the_answer_key(small_dataset_dir: Path) -> None:
    for eval_set in load_dataset(small_dataset_dir).sets:
        names = {u.filename for u in eval_set.uploads}
        assert names <= {"po.pdf", "invoice.pdf", "grn.pdf"}
        assert {u.doc_type for u in eval_set.uploads} == set(eval_set.truth.files)


def test_a_missing_grn_is_simply_not_uploaded(small_dataset_dir: Path) -> None:
    sets = load_dataset(small_dataset_dir).sets
    without = [s for s in sets if DocumentType.GOODS_RECEIPT not in s.truth.files]
    assert without  # the missing-GRN set drops the whole document
    assert all(u.doc_type is not DocumentType.GOODS_RECEIPT for s in without for u in s.uploads)


def test_dataset_hash_is_stable_and_covers_every_file(small_dataset_dir: Path, copy: Path) -> None:
    assert load_dataset(copy).sha256 == load_dataset(small_dataset_dir).sha256
    manifest = json.loads((copy / MANIFEST_FILE).read_text())
    first = next(iter(manifest["files_sha256"]))
    manifest["files_sha256"][first] = "0" * 64
    (copy / MANIFEST_FILE).write_text(json.dumps(manifest))
    with pytest.raises(DatasetError, match="differs from the manifest"):
        load_dataset(copy)


def test_a_changed_byte_is_refused_even_outside_the_limit(copy: Path) -> None:
    last_set = sorted(p for p in copy.iterdir() if p.is_dir())[-1]
    pdf = last_set / "invoice.pdf"
    pdf.write_bytes(pdf.read_bytes() + b"\n")
    with pytest.raises(DatasetError, match=r"invoice\.pdf differs.*generate_data"):
        load_dataset(copy, limit=1)


def test_a_missing_file_is_refused(copy: Path) -> None:
    (sorted(p for p in copy.iterdir() if p.is_dir())[0] / "history.json").unlink()
    with pytest.raises(DatasetError, match="missing"):
        load_dataset(copy)


def test_a_manifest_that_miscounts_is_refused(copy: Path) -> None:
    manifest = json.loads((copy / MANIFEST_FILE).read_text())
    manifest["set_count"] += 1
    (copy / MANIFEST_FILE).write_text(json.dumps(manifest))
    with pytest.raises(DatasetError, match="says 6"):
        load_dataset(copy)


def test_ground_truth_filed_under_the_wrong_set_is_refused(copy: Path) -> None:
    first, second = sorted(p for p in copy.iterdir() if p.is_dir())[:2]
    (first / "ground_truth.json").write_bytes((second / "ground_truth.json").read_bytes())
    manifest = json.loads((copy / MANIFEST_FILE).read_text())
    manifest["files_sha256"][f"{first.name}/ground_truth.json"] = manifest["files_sha256"][
        f"{second.name}/ground_truth.json"
    ]
    (copy / MANIFEST_FILE).write_text(json.dumps(manifest))
    with pytest.raises(DatasetError, match="ground truth is for"):
        load_dataset(copy)


def test_no_dataset_says_how_to_make_one(tmp_path: Path) -> None:
    with pytest.raises(DatasetError) as caught:
        load_dataset(tmp_path)
    assert GENERATE_HINT in str(caught.value)
