"""Deterministic Verifier: every rule, number formats, and its agreement with the matcher."""

from __future__ import annotations

from decimal import Decimal

import pytest

from tally_recon.agents.verifier import (
    check_text,
    to_decimal,
    uncited_numbers,
    verify_analysis,
)
from tally_recon.schemas.common import RecommendedAction, Severity
from tally_recon.schemas.matching import Discrepancy, Fact, FactKind
from tally_recon.schemas.review import CitedFact, ExceptionAnalysis, VerificationIssueKind
from tests.builders import finding

K = VerificationIssueKind


def analysis(
    d: Discrepancy,
    explanation: str | None = None,
    *,
    cited: tuple[tuple[str, str], ...] = (),
    severity: Severity = Severity.MEDIUM,
    action: RecommendedAction = RecommendedAction.HOLD,
) -> ExceptionAnalysis:
    return ExceptionAnalysis(
        discrepancy_id=d.id,
        explanation=explanation or d.summary,
        severity=severity,
        recommended_action=action,
        cited_facts=tuple(CitedFact(key=k, value=v) for k, v in cited),
        attempt=1,
    )


def kinds(d: Discrepancy, a: ExceptionAnalysis) -> list[K]:
    return [i.kind for i in verify_analysis(a, d).issues]


def fact(d: Discrepancy, suffix: str) -> Fact:
    return next(f for f in d.facts if f.key.endswith(suffix))


def test_matcher_summary_with_correct_citations_passes() -> None:
    d = finding("price")
    cited = tuple((f.key, f.value) for f in d.facts)
    result = verify_analysis(analysis(d, cited=cited), d)
    assert result.passed and result.issues == ()


def test_unknown_fact_key_is_rejected() -> None:
    d = finding("price")
    assert kinds(d, analysis(d, cited=(("invoice.discount", "5.00"),))) == [K.UNKNOWN_FACT_KEY]


def test_cited_value_must_equal_the_fact() -> None:
    d = finding("price")
    price = fact(d, "unit_price")
    assert kinds(d, analysis(d, cited=((price.key, "999.00"),))) == [K.FACT_VALUE_MISMATCH]


@pytest.mark.parametrize("written", ["1,05.00", "105", "105.0000", "₹105.00"])
def test_numeric_citations_compare_by_value_not_format(written: str) -> None:
    d = finding("price")
    price = next(f for f in d.facts if f.value == "105.00")
    assert kinds(d, analysis(d, cited=((price.key, written),))) == []


def test_text_citations_ignore_case_and_whitespace() -> None:
    d = Discrepancy.model_validate(
        {
            **finding("price").model_dump(),
            "facts": [*finding("price").model_dump()["facts"],
                      {"key": "vendor", "value": "Acme Ltd", "kind": "text"}],
        }
    )  # fmt: skip
    assert kinds(d, analysis(d, cited=(("vendor", "  acme ltd "),))) == []


@pytest.mark.parametrize(
    "extra", ["The real total is 98765.43.", "Overcharged by 50.00 in all.", "About 3 weeks late."]
)
def test_numbers_that_are_not_facts_are_rejected(extra: str) -> None:
    d = finding("price")
    issues = verify_analysis(analysis(d, f"{d.summary} {extra}"), d).issues
    assert [i.kind for i in issues] == [K.UNCITED_NUMBER]


def test_each_uncited_number_is_reported_once() -> None:
    d = finding("price")
    issues = verify_analysis(analysis(d, f"{d.summary} 77.10 and 77.10 again"), d).issues
    assert [i.detail for i in issues] == ["77.10"]


def test_numbers_inside_quoted_identifiers_are_not_quantities() -> None:
    facts = [
        Fact(key="invoice.invoice_number", value="INV-2026-0042", kind=FactKind.TEXT),
        Fact(key="invoice.line_no", value="2", kind=FactKind.COUNT),
    ]
    assert uncited_numbers("Invoice INV-2026-0042 line 2 is a three-way issue", facts) == []
    assert uncited_numbers("Invoice INV-2026-0043 line 2", facts) == ["0043"]


def test_identifier_stripping_respects_token_boundaries() -> None:
    facts = [Fact(key="po", value="PO-1", kind=FactKind.TEXT)]
    assert uncited_numbers("See PO-12.", facts) == ["12"]


def test_dates_may_be_quoted_whole_or_by_component() -> None:
    facts = [Fact(key="invoice.invoice_date", value="2026-12-01", kind=FactKind.DATE)]
    assert uncited_numbers("Dated 2026-12-01, i.e. 1 December 2026.", facts) == []
    assert uncited_numbers("Dated 2026-12-02.", facts) == ["02"]


def test_signs_and_thousands_separators_do_not_matter() -> None:
    facts = [Fact(key="difference", value="-1250.00", kind=FactKind.AMOUNT)]
    assert uncited_numbers("Short by 1,250.00 (-1250).", facts) == []


def test_numeric_fact_values_do_not_mask_longer_numbers() -> None:
    facts = [Fact(key="qty", value="10", kind=FactKind.QUANTITY)]
    assert uncited_numbers("10 units at 100.00", facts) == ["100.00"]


def test_action_must_be_allowed_for_the_type() -> None:
    d = finding("short")  # quantity variance: approve is not allowed
    assert kinds(d, analysis(d, action=RecommendedAction.APPROVE)) == [K.ACTION_NOT_ALLOWED]


def test_severity_may_not_go_below_the_floor() -> None:
    d = finding("short")  # floor: medium
    assert kinds(d, analysis(d, severity=Severity.LOW)) == [K.SEVERITY_BELOW_FLOOR]
    assert kinds(d, analysis(d, severity=Severity.HIGH)) == []


def test_all_failures_are_reported_together() -> None:
    d = finding("short")
    a = analysis(
        d, f"{d.summary} 4242.42", cited=(("nope", "1"),),
        severity=Severity.LOW, action=RecommendedAction.APPROVE,
    )  # fmt: skip
    assert set(kinds(d, a)) == set(K) - {K.FACT_VALUE_MISMATCH}


def test_analysis_for_another_discrepancy_is_a_caller_bug() -> None:
    a = analysis(finding("price"))
    with pytest.raises(ValueError, match="different discrepancy"):
        verify_analysis(a, finding("short"))


def test_check_text_is_reusable_for_emails() -> None:
    facts = {"amount": Fact(key="amount", value="10.00", kind=FactKind.AMOUNT)}
    assert check_text("Please credit 10.00.", [CitedFact(key="amount", value="10")], facts) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [("1,250.00", Decimal("1250.00")), ("9.80%", Decimal("9.80")), ("-", None), ("", None),
     ("1.2.3", None), ("abc", None)],
)  # fmt: skip
def test_to_decimal(text: str, expected: Decimal | None) -> None:
    assert to_decimal(text) == expected
