"""HTTP request/response bodies. Every error response uses :class:`ErrorResponse`."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from pydantic import Field

from tally_recon.errors import ErrorCode
from tally_recon.schemas.common import FrozenModel
from tally_recon.schemas.run import RunStatus


class FieldErrorDetail(FrozenModel):
    field: Annotated[str, Field(max_length=200)]
    message: Annotated[str, Field(max_length=300)]


class ErrorResponse(FrozenModel):
    """The one error shape returned by every endpoint.

    ``details`` is non-empty only for ``REQUEST_VALIDATION_FAILED``. Nothing here
    ever contains a stack trace, file path, key, SQL, or raw LLM output.
    """

    error_code: ErrorCode
    message: str
    request_id: str
    details: tuple[FieldErrorDetail, ...] = ()


class RunCreated(FrozenModel):
    run_id: UUID
    status: RunStatus
    reused: bool
    """True when identical documents were already processed (idempotent re-submit)."""
    events_url: str
    sample_id: str | None = None
    notice: str | None = None
    """Set when the server ran something other than what was asked (e.g. a cached sample
    because today's demo budget is spent)."""


class SampleSet(FrozenModel):
    id: Annotated[str, Field(pattern=r"^[a-z0-9_\-]{1,64}$")]
    title: str
    description: str
    expected_findings: tuple[str, ...]
