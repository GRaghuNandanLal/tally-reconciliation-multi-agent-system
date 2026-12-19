"""Exception Analyst Agent: one structured LLM call per discrepancy.

The LLM explains a matcher finding and recommends an action; it never decides whether
the finding is real. Its output is bound to the discrepancy id by code (the model never
sees or returns ids) and then checked by the deterministic Verifier.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

import structlog

from tally_recon.errors import BudgetExceededError, ErrorInfo, LLMError, LLMInvalidOutput
from tally_recon.llm.base import LLMRequest, StructuredLLM
from tally_recon.llm.prompts import analyst_prompt
from tally_recon.schemas.common import LLMUsage
from tally_recon.schemas.llm import LLMExceptionAnalysis
from tally_recon.schemas.matching import Discrepancy
from tally_recon.schemas.review import CitedFact, ExceptionAnalysis, VerificationResult

log = structlog.get_logger(__name__)

NODE = "analyst"
MAX_CONCURRENCY = 4


@dataclass(frozen=True)
class AnalysisOutcome:
    """One discrepancy's analysis **or** the typed error that prevented it."""

    discrepancy: Discrepancy
    analysis: ExceptionAnalysis | None
    error: ErrorInfo | None
    usage: LLMUsage
    model: str | None = None


def _issues_for_prompt(previous: VerificationResult | None) -> list[str]:
    if previous is None:
        return []
    return [f"{issue.kind.value}: {issue.detail}" for issue in previous.issues]


async def analyze(
    discrepancy: Discrepancy,
    llm: StructuredLLM,
    *,
    attempt: int,
    previous: VerificationResult | None = None,
) -> AnalysisOutcome:
    """Analyse one discrepancy. LLM and budget errors are returned, never raised."""
    if attempt not in (1, 2):
        raise ValueError("attempt must be 1 or 2")  # caller bug
    policy = discrepancy.policy
    system, user = analyst_prompt(
        discrepancy_type=discrepancy.type.value,
        summary=discrepancy.summary,
        facts={f.key: f.value for f in discrepancy.facts},
        severity_floor=policy.severity_floor.value,
        allowed_actions=[a.value for a in policy.allowed_actions],
        nonce_seed=discrepancy.id,
        previous_issues=_issues_for_prompt(previous),
    )
    usage = LLMUsage()
    try:
        response = await llm.complete(
            LLMRequest(schema=LLMExceptionAnalysis, system=system, user=user, node=NODE)
        )
        usage = response.usage
        wire = response.parsed
        if not wire.explanation.strip():
            raise LLMInvalidOutput("empty explanation")
        analysis = ExceptionAnalysis(
            discrepancy_id=discrepancy.id,
            explanation=wire.explanation.strip(),
            severity=wire.severity,
            recommended_action=wire.recommended_action,
            cited_facts=tuple(CitedFact(key=c.key, value=c.value) for c in wire.cited_facts),
            attempt=1 if attempt == 1 else 2,
        )
    except (LLMError, BudgetExceededError) as exc:
        log.warning(
            "analyst.failed", discrepancy_id=discrepancy.id, code=exc.code, detail=exc.detail
        )
        return AnalysisOutcome(discrepancy, None, exc.to_info(), usage)
    return AnalysisOutcome(discrepancy, analysis, None, usage, response.model)


async def analyze_many(
    items: Sequence[tuple[Discrepancy, VerificationResult | None]],
    llm: StructuredLLM,
    *,
    attempt: int,
    concurrency: int = MAX_CONCURRENCY,
) -> list[AnalysisOutcome]:
    """Analyse discrepancies concurrently (bounded), preserving input order."""
    semaphore = asyncio.Semaphore(concurrency)

    async def one(discrepancy: Discrepancy, previous: VerificationResult | None) -> AnalysisOutcome:
        async with semaphore:
            return await analyze(discrepancy, llm, attempt=attempt, previous=previous)

    return list(await asyncio.gather(*(one(d, prev) for d, prev in items)))
