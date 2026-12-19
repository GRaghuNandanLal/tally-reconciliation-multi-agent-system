"""The curated demo sets (``data/demo``), loaded once at startup.

A sample run uses the set's PDFs and its own invoice history, and (through the replay
cache) the model responses recorded for it. ``sample_id`` values from URLs are only ever
used as dictionary keys here, never joined into file paths.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import structlog

from tally_recon.agents.intake import Upload
from tally_recon.errors import RouteNotFoundError
from tally_recon.schemas.api import SampleSet
from tally_recon.schemas.common import DocumentType
from tally_recon.schemas.matching import InvoiceFingerprint

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class Sample:
    info: SampleSet
    uploads: tuple[Upload, ...]
    history: tuple[InvoiceFingerprint, ...]


class SampleLibrary:
    def __init__(self, samples: dict[str, Sample]) -> None:
        self._samples = samples

    @classmethod
    def load(cls, demo_dir: Path) -> SampleLibrary:
        index_path = demo_dir / "index.json"
        if not index_path.is_file():
            log.warning("samples.missing", demo_dir=str(demo_dir))
            return cls({})
        samples: dict[str, Sample] = {}
        for raw in json.loads(index_path.read_text(encoding="utf-8")):
            info = SampleSet.model_validate(raw)
            folder = demo_dir / info.id
            truth = json.loads((folder / "ground_truth.json").read_text(encoding="utf-8"))
            uploads = tuple(
                Upload(
                    doc_type=DocumentType(slot), filename=name, data=(folder / name).read_bytes()
                )
                for slot, name in sorted(truth["files"].items())
            )
            ledger = json.loads((folder / "history.json").read_text(encoding="utf-8"))
            history = tuple(InvoiceFingerprint.model_validate(p) for p in ledger["prior_invoices"])
            samples[info.id] = Sample(info, uploads, history)
        return cls(samples)

    def list(self) -> list[SampleSet]:
        return [s.info for s in self._samples.values()]

    def get(self, sample_id: str) -> Sample:
        try:
            return self._samples[sample_id]
        except KeyError:
            raise RouteNotFoundError(
                f"unknown sample {sample_id[:64]!r}", message="That sample does not exist."
            ) from None

    def history(self, sample_id: str) -> tuple[InvoiceFingerprint, ...]:
        return self.get(sample_id).history

    def __contains__(self, sample_id: object) -> bool:
        return sample_id in self._samples
