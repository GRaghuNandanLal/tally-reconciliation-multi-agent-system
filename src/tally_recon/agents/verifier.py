"""Verifier Agent (deterministic, no LLM): checks LLM prose against matcher facts.

Rules (docs/error-handling.md section 6):

1. every cited key exists among the facts                   -> ``unknown_fact_key``
2. every cited value equals that fact (numerically for
   numeric kinds, case-insensitively otherwise)             -> ``fact_value_mismatch``
3. every number in the prose is the value of some fact      -> ``uncited_number``
4. the recommended action is allowed for the type           -> ``action_not_allowed``
5. the severity is at or above the type's floor             -> ``severity_below_floor``

Rules 1-3 are shared with the vendor email check (:func:`check_text`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from decimal import Decimal, InvalidOperation

from tally_recon.schemas.common import SEVERITY_RANK
from tally_recon.schemas.matching import Discrepancy, Fact, FactKind
from tally_recon.schemas.review import (
    CitedFact,
    ExceptionAnalysis,
    VerificationIssue,
    VerificationIssueKind,
    VerificationResult,
)

Kind = VerificationIssueKind

NUMERIC_KINDS = frozenset({FactKind.AMOUNT, FactKind.QUANTITY, FactKind.PERCENT, FactKind.COUNT})

# A number as an analyst would write it: optional thousands commas, optional decimals.
_NUMBER = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")
_NOT_NUMERIC = re.compile(r"[^\d.\-]")
# Domain vocabulary that contains a digit but is not a quantity.
_VOCABULARY = re.compile(r"\b(?:3|three)[\s-]way\b", re.IGNORECASE)


def to_decimal(text: str) -> Decimal | None:
    """Parse a canonical or lightly formatted number (``"1,250.00"``, ``"9.80%"``)."""
    cleaned = _NOT_NUMERIC.sub("", text.replace(",", ""))
    if not cleaned or cleaned in {"-", "."}:
        return None
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def _allowed_numbers(facts: Iterable[Fact]) -> set[Decimal]:
    """Every number the prose may contain: numeric fact values (sign-free, because prose
    says "10.00 less" rather than "-10.00"), numbers inside text facts (line numbers, "30
    days"), and the day, month and year of date facts."""
    allowed: set[Decimal] = set()
    for fact in facts:
        if fact.kind in NUMERIC_KINDS and (value := to_decimal(fact.value)) is not None:
            allowed.add(abs(value))
        if fact.kind is FactKind.DATE:
            try:
                day = date.fromisoformat(fact.value)
            except ValueError:
                pass
            else:
                allowed.update(Decimal(part) for part in (day.year, day.month, day.day))
        allowed.update(Decimal(m.replace(",", "")) for m in _NUMBER.findall(fact.value))
    return allowed


def _values_equal(fact: Fact, cited: str) -> bool:
    if fact.kind in NUMERIC_KINDS:
        expected, actual = to_decimal(fact.value), to_decimal(cited)
        return expected is not None and expected == actual
    return fact.value.strip().casefold() == cited.strip().casefold()


def _strip_quoted_values(text: str, facts: Iterable[Fact]) -> str:
    """Remove text, date and currency fact values quoted verbatim (identifiers such as
    ``PKG-3040`` contain digits that are citations, not quantities). Matches whole tokens
    only, longest first, so ``PO-1`` cannot eat into ``PO-12``. Numeric facts are not
    stripped: they are compared numerically."""
    values = {f.value.strip() for f in facts if f.kind not in NUMERIC_KINDS and f.value.strip()}
    for value in sorted(values, key=len, reverse=True):
        pattern = rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])"
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    return _VOCABULARY.sub(" ", text)


def uncited_numbers(text: str, facts: Sequence[Fact]) -> list[str]:
    """Numbers in ``text`` that are not the value of any fact, in order of appearance."""
    allowed = _allowed_numbers(facts)
    found = []
    for token in _NUMBER.findall(_strip_quoted_values(text, facts)):
        value = to_decimal(token)
        if value is not None and abs(value) not in allowed:
            found.append(token)
    return found


def check_text(
    text: str, cited: Sequence[CitedFact], facts: Mapping[str, Fact]
) -> list[VerificationIssue]:
    """Rules 1-3: citations must exist and match; prose may only contain fact numbers."""
    issues: list[VerificationIssue] = []
    for c in cited:
        fact = facts.get(c.key)
        if fact is None:
            issues.append(VerificationIssue(kind=Kind.UNKNOWN_FACT_KEY, detail=c.key[:120]))
        elif not _values_equal(fact, c.value):
            issues.append(
                VerificationIssue(
                    kind=Kind.FACT_VALUE_MISMATCH,
                    detail=f"{c.key[:120]}: cited {c.value[:60]!r}, fact is {fact.value[:60]!r}",
                )
            )
    for token in dict.fromkeys(uncited_numbers(text, list(facts.values()))):
        issues.append(VerificationIssue(kind=Kind.UNCITED_NUMBER, detail=token[:60]))
    return issues


def verify_analysis(analysis: ExceptionAnalysis, discrepancy: Discrepancy) -> VerificationResult:
    if analysis.discrepancy_id != discrepancy.id:
        raise ValueError("analysis is bound to a different discrepancy")  # caller bug
    facts = {f.key: f for f in discrepancy.facts}
    issues = check_text(analysis.explanation, analysis.cited_facts, facts)
    policy = discrepancy.policy
    if analysis.recommended_action not in policy.allowed_actions:
        allowed = ", ".join(sorted(a.value for a in policy.allowed_actions))
        issues.append(
            VerificationIssue(
                kind=Kind.ACTION_NOT_ALLOWED,
                detail=f"{analysis.recommended_action.value} is not allowed; use one of: {allowed}",
            )
        )
    if SEVERITY_RANK[analysis.severity] < SEVERITY_RANK[policy.severity_floor]:
        issues.append(
            VerificationIssue(
                kind=Kind.SEVERITY_BELOW_FLOOR,
                detail=f"severity must be at least {policy.severity_floor.value}",
            )
        )
    return VerificationResult(
        discrepancy_id=discrepancy.id,
        attempt=analysis.attempt,
        passed=not issues,
        issues=tuple(issues),
    )
