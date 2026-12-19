"""Test doubles for the agent layer.

``FactfulLLM`` answers extraction from the generator's ground truth (via the echo oracle)
and answers analysis/email requests using ONLY the facts in the prompt, the way a
well-behaved model should. Knobs make it misbehave in controlled ways.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from datagen.echo import echo_llm
from datagen.offline import (
    EXTRACTION_SCHEMAS,
    fact_based_analysis,
    fact_based_email,
)
from tally_recon.errors import AppError
from tally_recon.llm.base import LLMRequest, LLMResponse
from tally_recon.llm.scripted import ScriptedLLM
from tally_recon.schemas.common import LLMUsage, RecommendedAction
from tally_recon.schemas.ground_truth import GroundTruthSet
from tally_recon.schemas.llm import (
    LLMEmailDraft,
    LLMExceptionAnalysis,
)


@dataclass
class FactfulLLM:
    truth: GroundTruthSet | None = None
    bad_first_attempt: bool = False
    """Attempt 1 quotes a number that is not a fact; the revision is correct."""
    always_bad: bool = False
    analysis_error: AppError | None = None
    email_error: AppError | None = None
    bad_email: bool = False
    crash: BaseException | None = None
    """Raised from every call (a bug in a dependency, not an LLM error)."""
    delay_s: float = 0.0
    action: RecommendedAction | None = None
    """Recommend this action when allowed (default: the first allowed, alphabetically)."""
    model_name: str = "factful"
    requests: list[LLMRequest[Any]] = field(default_factory=list)
    _extractor: ScriptedLLM | None = None

    def __post_init__(self) -> None:
        if self.truth is not None:
            self._extractor = echo_llm(self.truth)

    async def complete[T: BaseModel](self, request: LLMRequest[T]) -> LLMResponse[T]:
        self.requests.append(request)
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.crash is not None:
            raise self.crash
        if request.schema in EXTRACTION_SCHEMAS:
            assert self._extractor is not None, "FactfulLLM needs ground truth to extract"
            return await self._extractor.complete(request)
        usage = LLMUsage(calls=1, input_tokens=len(request.user) // 4, output_tokens=120)
        if request.schema is LLMExceptionAnalysis:
            if self.analysis_error is not None:
                raise self.analysis_error
            parsed: BaseModel = self._analysis(request)
        elif request.schema is LLMEmailDraft:
            if self.email_error is not None:
                raise self.email_error
            parsed = self._email(request)
        else:  # pragma: no cover - test bug
            raise AssertionError(f"unexpected schema {request.schema}")
        assert isinstance(parsed, request.schema)
        return LLMResponse(parsed=parsed, model=self.model_name, usage=usage)

    def _analysis(self, request: LLMRequest[Any]) -> LLMExceptionAnalysis:
        revision = "previous answer was rejected" in request.user
        bad = self.always_bad or (self.bad_first_attempt and not revision)
        extra = " The total impact is 98765.43." if bad else ""
        return fact_based_analysis(request, action=self.action, extra=extra)

    def _email(self, request: LLMRequest[Any]) -> LLMEmailDraft:
        extra = "\nWe will pay 12345.67 next week." if self.bad_email else ""
        return fact_based_email(request, extra=extra)


def schemas_requested(llm: FactfulLLM) -> list[str]:
    return [r.schema.__name__ for r in llm.requests]


def only(items: Iterable[Any]) -> Any:
    (item,) = list(items)
    return item


@dataclass
class RoutingLLM:
    """Extraction from ``extract`` (e.g. the echo oracle), everything else from ``rest``
    (e.g. the real resilient client against a fake HTTP endpoint)."""

    extract: Any
    rest: Any
    model_name: str = "routing"

    async def complete[T: BaseModel](self, request: LLMRequest[T]) -> LLMResponse[T]:
        target = self.extract if request.schema in EXTRACTION_SCHEMAS else self.rest
        response: LLMResponse[T] = await target.complete(request)
        return response


@dataclass
class TamperingLLM:
    """Passes calls through, rewriting responses of one schema (simulates a model that
    returns valid-but-wrong output)."""

    inner: Any
    schema: type[BaseModel]
    change: Any
    model_name: str = "tampering"

    async def complete[T: BaseModel](self, request: LLMRequest[T]) -> LLMResponse[T]:
        response: LLMResponse[T] = await self.inner.complete(request)
        if request.schema is self.schema:
            changed = self.change(response.parsed)
            return LLMResponse(parsed=changed, model=response.model, usage=response.usage)
        return response
