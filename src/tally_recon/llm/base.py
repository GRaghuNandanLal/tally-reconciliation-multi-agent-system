"""The single interface every agent uses to call a language model.

Agents depend on :class:`StructuredLLM` only. Implementations:

* ``ScriptedLLM`` (tests, eval smoke test): returns pre-built responses or raises errors.
* ``ResilientLLM`` (production): retries, breaker, budgets, repair, usage.

Contract for implementations: return an instance of ``request.schema`` that has passed
Pydantic validation, or raise an ``LLMError`` / ``BudgetExceededError``. Never return
raw text, never raise anything else for provider problems.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel

from tally_recon.schemas.common import LLMUsage


@dataclass(frozen=True)
class LLMRequest[T: BaseModel]:
    schema: type[T]
    system: str
    user: str
    node: str
    """Graph node making the call (for usage accounting, logs and traces)."""
    max_output_tokens: int = 4000


@dataclass(frozen=True)
class LLMResponse[T: BaseModel]:
    parsed: T
    model: str
    usage: LLMUsage


class StructuredLLM(Protocol):
    async def complete[T: BaseModel](self, request: LLMRequest[T]) -> LLMResponse[T]: ...
