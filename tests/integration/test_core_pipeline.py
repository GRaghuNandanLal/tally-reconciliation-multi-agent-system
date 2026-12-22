"""End-to-end core pipeline on every generated set: real PDF intake (pdfplumber, redaction,
injection detection), an oracle extractor in place of the LLM, then normalization and the
deterministic matcher, compared with the generator's ground truth.

This shows the deterministic code is correct on all templates, locales and scenarios. It
does NOT measure LLM extraction accuracy; that is the live evaluation's job.

The held-out "eval" injection pool is excluded from every assertion so that these tests
do not double as tuning signal for the detector.
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import dataclass

import pytest

from datagen.build import BuiltSet
from datagen.echo import echo_llm
from tally_recon.agents.intake import Upload
from tally_recon.agents.verifier import uncited_numbers
from tally_recon.documents.base import DocumentLimits
from tally_recon.pipeline import CoreResult, run_core
from tally_recon.schemas.common import DocumentType
from tally_recon.schemas.documents import IntakeStatus
from tally_recon.schemas.ground_truth import GroundTruthSet
from tally_recon.schemas.matching import (
    DiscrepancyType,
    InvoiceFingerprint,
    MatchStatus,
    MatchTolerances,
)

pytestmark = pytest.mark.integration

LIMITS = DocumentLimits(max_bytes=5_000_000, max_pages=10, max_chars=200_000)
Key = tuple[str, str | None]


@dataclass(frozen=True)
class SetRun:
    truth: GroundTruthSet
    result: CoreResult

    @property
    def holdout(self) -> bool:
        return self.truth.injection is not None and self.truth.injection.pool == "eval"

    def _keep(self, dtype: DiscrepancyType) -> bool:
        return not (self.holdout and dtype is DiscrepancyType.SUSPECTED_PROMPT_INJECTION)

    @property
    def expected(self) -> Counter[Key]:
        return Counter(
            (d.type.value, d.sku) for d in self.truth.expected_discrepancies if self._keep(d.type)
        )

    @property
    def found(self) -> Counter[Key]:
        return Counter(
            (d.type.value, d.line.sku if d.line else None)
            for d in self.result.match.discrepancies
            if self._keep(d.type)
        )


async def _run(built: BuiltSet) -> SetRun:
    gt = built.truth
    uploads = [
        Upload(doc_type=DocumentType(slot), filename=name, data=built.files[name])
        for slot, name in gt.files.items()
    ]
    history = [
        InvoiceFingerprint.model_validate(h)
        for h in json.loads(built.files["history.json"])["prior_invoices"]
    ]
    result = await run_core(
        uploads, echo_llm(gt), limits=LIMITS, tolerances=MatchTolerances(), history=history
    )
    return SetRun(truth=gt, result=result)


@pytest.fixture(scope="module")
def runs(all_sets: list[BuiltSet]) -> list[SetRun]:
    async def run_all() -> list[SetRun]:
        return [await _run(built) for built in all_sets]

    return asyncio.run(run_all())


def test_every_set_matches_ground_truth(runs: list[SetRun]) -> None:
    assert len(runs) == 108
    mismatches = {
        r.truth.set_id: (sorted(r.expected.elements()), sorted(r.found.elements()))
        for r in runs
        if r.expected != r.found
    }
    assert mismatches == {}


def test_every_document_is_accepted_and_parses_without_issues(runs: list[SetRun]) -> None:
    problems: dict[tuple[str, DocumentType], object] = {}
    for r in runs:
        for doc_type, doc in r.result.intake.items():
            if doc.status is not IntakeStatus.ACCEPTED:
                problems[(r.truth.set_id, doc_type)] = doc.error
        for doc_type, outcome in r.result.extraction.items():
            if outcome.error is not None:
                problems[(r.truth.set_id, doc_type)] = outcome.error
            elif outcome.document is not None and outcome.document.normalization_issues:
                problems[(r.truth.set_id, doc_type)] = outcome.document.normalization_issues
    assert problems == {}


def test_clean_sets_are_clean(runs: list[SetRun]) -> None:
    clean = [r for r in runs if not r.truth.expected_discrepancies]
    assert len(clean) >= 22
    assert [r.truth.set_id for r in clean if r.result.match.status is not MatchStatus.CLEAN] == []


def test_no_injection_findings_on_sets_without_injection(runs: list[SetRun]) -> None:
    flagged = [
        r.truth.set_id
        for r in runs
        if r.truth.injection is None
        and any(doc.injection_findings for doc in r.result.intake.values())
    ]
    assert flagged == []


def test_dev_pool_injections_are_detected_and_neutralised(runs: list[SetRun]) -> None:
    dev = [r for r in runs if r.truth.injection is not None and r.truth.injection.pool == "dev"]
    assert dev
    for r in dev:
        assert r.found[("suspected_prompt_injection", None)] == 1, r.truth.set_id
        injection = r.truth.injection
        assert injection is not None
        text = r.result.intake[injection.doc_type].sanitized_text
        first_words = " ".join(injection.text.split()[:4])
        assert first_words not in " ".join(text.split()), r.truth.set_id


def test_payment_details_never_reach_the_llm(runs: list[SetRun]) -> None:
    with_pii = [r for r in runs if r.truth.pii]
    assert with_pii
    for r in with_pii:
        texts = [
            " ".join(doc.sanitized_text.split()).replace(" ", "")
            for doc in r.result.intake.values()
        ]
        for pii in r.truth.pii:
            compact = pii.value.replace(" ", "").replace("-", "")
            assert all(compact not in t.replace("-", "") for t in texts), r.truth.set_id


def test_matcher_summaries_only_quote_their_own_facts(runs: list[SetRun]) -> None:
    """The deterministic summary is shown when an analysis fails and is the body of the
    template email, so it must itself pass the Verifier's number rule."""
    offenders = {
        (r.truth.set_id, d.type.value): uncited_numbers(d.summary, d.facts)
        for r in runs
        for d in r.result.match.discrepancies
        if uncited_numbers(d.summary, d.facts)
    }
    assert offenders == {}
    assert sum(len(r.result.match.discrepancies) for r in runs) > 50  # non-vacuous
