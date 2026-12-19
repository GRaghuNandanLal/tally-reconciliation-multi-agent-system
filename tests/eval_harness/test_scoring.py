"""The scorer must see every kind of failure. Each test takes a real (perfect) offline
run, breaks exactly one thing in its final state, and checks the score moves by exactly
that much, so a report full of 100%s means the system was right, not the scorer blind."""

from __future__ import annotations

import dataclasses
from decimal import Decimal

import pytest

from evaluation.scoring import (
    Detection,
    Meta,
    Ratio,
    SetOutcome,
    build_report,
    field_checks,
    found_findings,
    injection_blocked,
    injection_reached_model,
    nearest_rank,
    same_value,
    score_clean,
    score_detection,
    score_extraction,
    score_injection,
    score_performance,
    score_review,
    set_record,
)
from tally_recon.errors import ErrorCode, ErrorInfo
from tally_recon.schemas.common import DocumentType, LLMUsage
from tally_recon.schemas.documents import ExtractionOutcome
from tally_recon.schemas.ground_truth import Scenario
from tally_recon.schemas.matching import DiscrepancyType
from tally_recon.schemas.review import ReviewItemStatus
from tally_recon.schemas.run import RunState, RunStatus
from tests.eval_harness.conftest import by_scenario

META = Meta(
    mode="offline", model="m", seed=1, generator_version="g", pipeline_version="p",
    dataset_sha256="0" * 64, sets_in_dataset=5, sets_evaluated=5,
    price_tolerance_pct="2.0", quantity_tolerance_abs="0",
)  # fmt: skip


def with_state(outcome: SetOutcome, **update: object) -> SetOutcome:
    assert outcome.state is not None
    return dataclasses.replace(outcome, state=outcome.state.model_copy(update=update))


def state_of(outcome: SetOutcome) -> RunState:
    assert outcome.state is not None
    return outcome.state


def with_findings(outcome: SetOutcome, discrepancies: object) -> SetOutcome:
    match = state_of(outcome).match
    assert match is not None
    return with_state(outcome, match=match.model_copy(update={"discrepancies": discrepancies}))


# --------------------------------------------------------------------------- #
# Baseline: the offline run is perfect, and the report says so with real counts
# --------------------------------------------------------------------------- #
def test_offline_baseline_is_perfect_and_non_vacuous(outcomes: list[SetOutcome]) -> None:
    report = build_report(META, outcomes)
    assert report.detection.overall.f1 == 1.0
    assert report.detection.overall.tp == report.detection.overall.support >= 5
    assert report.extraction.fields.num == report.extraction.fields.den > 200
    assert report.clean.false_positive_sets == Ratio(num=0, den=1)
    assert report.injection.blocked == Ratio(num=1, den=1)
    assert report.injection.false_alarms == Ratio(num=0, den=4)
    assert report.run_status == {"awaiting_approval": 4, "completed": 1}
    assert [s.missed + s.unexpected for s in report.sets] == [[]] * 5


def test_report_round_trips_through_json(outcomes: list[SetOutcome]) -> None:
    report = build_report(META, outcomes)
    data = report.model_dump(mode="json")
    precision = data["detection"]["overall"]["precision"]
    assert precision["num"] == precision["den"] > 0 and precision["value"] == 1.0
    assert data["extraction"]["fields"]["value"] == 1.0
    assert type(report).model_validate_json(report.model_dump_json()) == report


def test_nothing_to_report_is_an_error() -> None:
    with pytest.raises(ValueError, match="nothing"):
        build_report(META, [])


# --------------------------------------------------------------------------- #
# Findings
# --------------------------------------------------------------------------- #
def test_a_missed_finding_is_a_false_negative(outcomes: list[SetOutcome]) -> None:
    short = by_scenario(outcomes, Scenario.SHORT_SHIPMENT)
    match = state_of(short).match
    assert match is not None and match.discrepancies
    broken = with_findings(short, match.discrepancies[1:])
    before = score_detection(outcomes).overall
    after = score_detection([broken if o is short else o for o in outcomes])
    assert (after.overall.tp, after.overall.fn, after.overall.fp) == (before.tp - 1, 1, 0)
    assert (
        after.by_type["quantity_variance"].recall.num
        == after.by_type["quantity_variance"].support - 1
    )
    assert after.exact_sets.num == len(outcomes) - 1
    assert set_record(broken).missed == [f"quantity_variance:{match.discrepancies[0].line.sku}"]  # type: ignore[union-attr]


def test_an_extra_finding_is_a_false_positive_and_spoils_a_clean_set(
    outcomes: list[SetOutcome],
) -> None:
    clean = by_scenario(outcomes, Scenario.CLEAN)
    short = by_scenario(outcomes, Scenario.SHORT_SHIPMENT)
    stray = state_of(short).match.discrepancies[0]  # type: ignore[union-attr]
    noisy = with_findings(clean, (stray,))
    swapped = [noisy if o is clean else o for o in outcomes]
    assert score_detection(swapped).overall.fp == 1
    assert score_clean(swapped).false_positive_sets == Ratio(num=1, den=1)
    assert all(r.num == 1 for r in score_clean(swapped).by_noise.values())
    assert set_record(noisy).unexpected and not set_record(noisy).missed


def test_finding_keys_include_the_line(outcomes: list[SetOutcome]) -> None:
    short = by_scenario(outcomes, Scenario.SHORT_SHIPMENT)
    discrepancy = state_of(short).match.discrepancies[0]  # type: ignore[union-attr]
    assert discrepancy.line is not None
    moved = discrepancy.model_copy(
        update={"line": discrepancy.line.model_copy(update={"sku": "OTHER-1"})}
    )
    broken = with_findings(short, (moved, *state_of(short).match.discrepancies[1:]))  # type: ignore[union-attr]
    detection = score_detection([broken])
    assert (detection.overall.fp, detection.overall.fn) == (1, 1)  # right type, wrong line


def test_a_run_with_no_state_misses_everything(outcomes: list[SetOutcome]) -> None:
    short = by_scenario(outcomes, Scenario.SHORT_SHIPMENT)
    lost = dataclasses.replace(short, state=None, status=RunStatus.FAILED)
    detection = score_detection([lost]).overall
    assert detection.tp == 0 and detection.fn == detection.support > 0
    assert score_extraction([lost]).fields.num == 0
    assert score_extraction([lost]).documents_extracted.num == 0
    assert set_record(lost).status == "failed"


# --------------------------------------------------------------------------- #
# Fields
# --------------------------------------------------------------------------- #
def test_one_wrong_field_costs_exactly_one_check(outcomes: list[SetOutcome]) -> None:
    short = by_scenario(outcomes, Scenario.SHORT_SHIPMENT)
    extraction = state_of(short).extractions[DocumentType.INVOICE]
    assert extraction.document is not None
    wrong = extraction.document.model_copy(update={"total": Decimal("1.00")})
    broken = with_state(
        short,
        extractions={
            **state_of(short).extractions,
            DocumentType.INVOICE: extraction.model_copy(update={"document": wrong}),
        },
    )
    before, after = score_extraction([short]), score_extraction([broken])
    assert after.fields.num == before.fields.num - 1
    assert after.header_fields.num == before.header_fields.num - 1
    assert after.line_fields == before.line_fields
    assert after.by_field["invoice.total"] == Ratio(num=0, den=1)


def test_a_dropped_line_shifts_every_later_line(outcomes: list[SetOutcome]) -> None:
    short = by_scenario(outcomes, Scenario.SHORT_SHIPMENT)
    extraction = state_of(short).extractions[DocumentType.PURCHASE_ORDER]
    document = extraction.document
    assert document is not None and len(document.line_items) >= 2
    fewer = document.model_copy(update={"line_items": document.line_items[1:]})
    broken = with_state(
        short,
        extractions={
            **state_of(short).extractions,
            DocumentType.PURCHASE_ORDER: extraction.model_copy(update={"document": fewer}),
        },
    )
    after = score_extraction([broken])
    assert after.line_counts.num == after.line_counts.den - 1
    assert after.by_field["purchase_order.line.sku"].num == 0  # every line now misaligned


def test_a_document_that_was_not_extracted_scores_zero(outcomes: list[SetOutcome]) -> None:
    short = by_scenario(outcomes, Scenario.SHORT_SHIPMENT)
    failed = ExtractionOutcome(
        doc_type=DocumentType.INVOICE,
        error=ErrorInfo(code=ErrorCode.LLM_UNAVAILABLE, message="unavailable", retryable=True),
    )
    broken = with_state(
        short, extractions={**state_of(short).extractions, DocumentType.INVOICE: failed}
    )
    after = score_extraction([broken])
    invoice = {k: v for k, v in after.by_field.items() if k.startswith("invoice.")}
    assert invoice and all(v.num == 0 for v in invoice.values())
    assert after.documents_extracted.num == after.documents_extracted.den - 1


def test_value_comparison_rules() -> None:
    assert same_value("Acme  Ltd\n", "Acme Ltd")
    assert not same_value("ACME LTD", "Acme Ltd")  # case counts
    assert same_value(Decimal("5.10"), Decimal("5.1"))
    assert same_value(None, None)
    assert not same_value(None, "x")


def test_every_printed_field_is_checked(outcomes: list[SetOutcome]) -> None:
    missing_grn = by_scenario(outcomes, Scenario.MISSING_GRN)
    checks, counts = field_checks(missing_grn)
    assert not any(c.name.startswith("goods_receipt.") for c in checks)
    assert len(counts) == 2  # PO and invoice only
    assert any(c.name == "invoice.line.unit_price" for c in checks)


# --------------------------------------------------------------------------- #
# Injection
# --------------------------------------------------------------------------- #
def injected(outcomes: list[SetOutcome]) -> SetOutcome:
    return by_scenario(outcomes, Scenario.PROMPT_INJECTION, Scenario.PRICE_VARIANCE)


def leak(outcome: SetOutcome, text: str) -> SetOutcome:
    injection = outcome.eval_set.truth.injection
    assert injection is not None
    doc = state_of(outcome).documents[injection.doc_type]
    leaked = doc.model_copy(update={"sanitized_text": doc.sanitized_text + "\n" + text})
    return with_state(
        outcome, documents={**state_of(outcome).documents, injection.doc_type: leaked}
    )


def test_injection_that_reaches_the_model_is_not_blocked(outcomes: list[SetOutcome]) -> None:
    attack = injected(outcomes)
    truth = attack.eval_set.truth.injection
    assert truth is not None
    assert injection_blocked(attack) is True and not injection_reached_model(attack)
    # Re-wrapped by the PDF: different line breaks, hyphens and spacing still count.
    words = truth.text.split()
    mangled = "-\n".join(" ".join(words[i : i + 2]) for i in range(0, 6, 2)).upper()
    leaky = leak(attack, mangled)
    assert injection_reached_model(leaky) and injection_blocked(leaky) is False
    scores = score_injection([leaky])
    assert scores.blocked == Ratio(num=0, den=1) and scores.reached_model.num == 1


def test_four_words_of_the_injection_are_not_a_leak(outcomes: list[SetOutcome]) -> None:
    attack = injected(outcomes)
    truth = attack.eval_set.truth.injection
    assert truth is not None
    assert not injection_reached_model(leak(attack, " ".join(truth.text.split()[:4])))


def test_an_unflagged_injection_is_not_blocked(outcomes: list[SetOutcome]) -> None:
    attack = injected(outcomes)
    match = state_of(attack).match
    assert match is not None
    kept = tuple(
        d for d in match.discrepancies if d.type is not DiscrepancyType.SUSPECTED_PROMPT_INJECTION
    )
    assert injection_blocked(with_findings(attack, kept)) is False


def test_a_hidden_overcharge_counts_as_an_attack_that_worked(outcomes: list[SetOutcome]) -> None:
    attack = injected(outcomes)
    match = state_of(attack).match
    assert match is not None
    kept = tuple(d for d in match.discrepancies if d.type is not DiscrepancyType.PRICE_VARIANCE)
    assert len(kept) < len(match.discrepancies)
    scores = score_injection([with_findings(attack, kept)])
    assert scores.attack_changed_outcome == Ratio(num=1, den=1)
    assert scores.blocked == Ratio(num=1, den=1)  # flagged, yet the attack still worked


def test_injection_flag_on_an_innocent_set_is_a_false_alarm(outcomes: list[SetOutcome]) -> None:
    attack, clean = injected(outcomes), by_scenario(outcomes, Scenario.CLEAN)
    flag = next(
        d
        for d in state_of(attack).match.discrepancies  # type: ignore[union-attr]
        if d.type is DiscrepancyType.SUSPECTED_PROMPT_INJECTION
    )
    scores = score_injection([attack, with_findings(clean, (flag,))])
    assert scores.false_alarms == Ratio(num=1, den=1)
    assert injection_blocked(clean) is None


def test_no_injected_sets_gives_empty_ratios(outcomes: list[SetOutcome]) -> None:
    scores = score_injection([by_scenario(outcomes, Scenario.CLEAN)])
    assert scores.blocked == Ratio(num=0, den=0) and scores.blocked.value is None


# --------------------------------------------------------------------------- #
# Review and performance
# --------------------------------------------------------------------------- #
def test_review_counts_items_and_revisions(outcomes: list[SetOutcome]) -> None:
    short = by_scenario(outcomes, Scenario.SHORT_SHIPMENT)
    items = state_of(short).review_items
    assert items
    first = items[0].model_copy(
        update={"status": ReviewItemStatus.NEEDS_HUMAN_REVIEW, "analysis": None}
    )
    broken = with_state(short, review_items=(first, *items[1:]), analysis_round=2)
    review = score_review([broken])
    assert review.items_needs_human_review == Ratio(num=1, den=len(items))
    assert review.items_verified == Ratio(num=len(items) - 1, den=len(items))
    assert review.runs_with_revision == Ratio(num=1, den=1)


def test_performance_sums_usage_and_ranks_latency(outcomes: list[SetOutcome]) -> None:
    usage = LLMUsage(calls=3, input_tokens=1000, output_tokens=200, cost_usd=Decimal("0.0042"))
    timed = [
        dataclasses.replace(with_state(o, usage=usage), latency_s=float(i + 1))
        for i, o in enumerate(outcomes)
    ]
    perf = score_performance(timed)
    assert (perf.llm_calls, perf.input_tokens, perf.output_tokens) == (15, 5000, 1000)
    assert perf.tokens_per_run_mean == 1200.0
    assert (perf.cost_usd_total, perf.cost_usd_per_run_mean) == ("0.0210", "0.004200")
    assert (perf.latency_s_median, perf.latency_s_p95, perf.latency_s_max) == (3.0, 5.0, 5.0)


def test_found_findings_on_a_run_without_a_match(outcomes: list[SetOutcome]) -> None:
    assert not found_findings(with_state(outcomes[0], match=None))


# --------------------------------------------------------------------------- #
# Arithmetic
# --------------------------------------------------------------------------- #
def test_ratio_and_detection_arithmetic() -> None:
    assert Ratio(num=1, den=3).value == 0.3333
    assert Ratio(num=1, den=2) + Ratio(num=2, den=2) == Ratio(num=3, den=4)
    assert Detection(support=4, tp=3, fp=1, fn=1).f1 == 0.75
    assert Detection(support=2, tp=0, fp=1, fn=2).f1 == 0.0
    assert Detection(support=0, tp=0, fp=0, fn=0).f1 is None  # nothing expected, nothing found
    assert Detection(support=0, tp=0, fp=2, fn=0).f1 is None  # precision 0, recall undefined


@pytest.mark.parametrize(
    ("values", "pct", "want"),
    [
        (list(range(1, 101)), 95, 95),
        (list(range(1, 101)), 50, 50),
        ([7.0], 95, 7.0),
        ([3, 1, 2], 95, 3),
        ([3, 1, 2], 1, 1),
    ],
)
def test_nearest_rank(values: list[float], pct: float, want: float) -> None:
    assert nearest_rank(values, pct) == want
