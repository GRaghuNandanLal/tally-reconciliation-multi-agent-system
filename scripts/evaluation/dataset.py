"""Load the generated evaluation sets, and prove they are the ones the seed produces.

The pipeline is given what a user would upload: the PDFs under their fixed file names and
the invoice history. The answer key (``ground_truth.json``) is loaded alongside, for
scoring only; the harness never hands it to the pipeline. (In offline mode it does hand
it to the stand-in *model*, which is the point of an oracle; see ``runner.py``.)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from datagen.build import GRN_FILE, HISTORY_FILE, INVOICE_FILE, PO_FILE, TRUTH_FILE
from tally_recon.agents.intake import Upload
from tally_recon.schemas.common import DocumentType
from tally_recon.schemas.ground_truth import DatasetManifest, GroundTruthSet
from tally_recon.schemas.matching import InvoiceFingerprint

MANIFEST_FILE = "manifest.json"
GENERATE_HINT = "uv run python scripts/generate_data.py --what eval"

# What a user uploads, by file name. Missing files are simply not uploaded.
UPLOAD_SLOTS = (
    (PO_FILE, DocumentType.PURCHASE_ORDER),
    (INVOICE_FILE, DocumentType.INVOICE),
    (GRN_FILE, DocumentType.GOODS_RECEIPT),
)


class DatasetError(Exception):
    """The dataset is missing or is not byte-identical to what the generator wrote."""


@dataclass(frozen=True)
class EvalSet:
    set_id: str
    uploads: tuple[Upload, ...]
    history: tuple[InvoiceFingerprint, ...]
    truth: GroundTruthSet

    @classmethod
    def from_files(cls, set_id: str, files: dict[str, bytes]) -> EvalSet:
        uploads = tuple(
            Upload(doc_type=doc_type, filename=name, data=files[name])
            for name, doc_type in UPLOAD_SLOTS
            if name in files
        )
        ledger = json.loads(files[HISTORY_FILE])
        history = tuple(InvoiceFingerprint.model_validate(p) for p in ledger["prior_invoices"])
        truth = GroundTruthSet.model_validate_json(files[TRUTH_FILE])
        if truth.set_id != set_id:
            raise DatasetError(f"{set_id}: ground truth is for {truth.set_id}")
        return cls(set_id, uploads, history, truth)


@dataclass(frozen=True)
class Dataset:
    manifest: DatasetManifest
    sets: tuple[EvalSet, ...]

    @property
    def sha256(self) -> str:
        """One hash over every file hash: two runs on the same bytes report the same value."""
        lines = "".join(f"{k} {v}\n" for k, v in sorted(self.manifest.files_sha256.items()))
        return hashlib.sha256(lines.encode()).hexdigest()


def load_dataset(directory: Path, *, limit: int | None = None) -> Dataset:
    """Read and verify every set (sorted by id), then keep the first ``limit``.

    Verification always covers the whole dataset, so a partial run still proves it ran on
    the seed's data.
    """
    manifest_path = directory / MANIFEST_FILE
    if not manifest_path.is_file():
        raise DatasetError(f"no dataset at {directory}. Generate it with: {GENERATE_HINT}")
    manifest = DatasetManifest.model_validate_json(manifest_path.read_bytes())

    files_by_set: dict[str, dict[str, bytes]] = {}
    for key, expected in manifest.files_sha256.items():
        set_id, _, name = key.partition("/")
        path = directory / set_id / name
        if not path.is_file():
            raise DatasetError(f"{key} is listed in the manifest but missing. {GENERATE_HINT}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise DatasetError(f"{key} differs from the manifest. Regenerate: {GENERATE_HINT}")
        files_by_set.setdefault(set_id, {})[name] = data
    if len(files_by_set) != manifest.set_count:
        raise DatasetError(f"manifest lists {len(files_by_set)} sets, says {manifest.set_count}")

    ids = sorted(files_by_set)
    if limit is not None:
        ids = ids[:limit]
    return Dataset(manifest, tuple(EvalSet.from_files(i, files_by_set[i]) for i in ids))
