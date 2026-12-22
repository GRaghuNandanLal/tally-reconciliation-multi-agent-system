"""HTTP routes. Handlers stay thin: validate, call the run service, shape the response."""

from __future__ import annotations

import asyncio
import re
import secrets
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import Field, ValidationError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from tally_recon.agents.intake import Upload
from tally_recon.api.errors import from_validation_error
from tally_recon.api.middleware import client_ip
from tally_recon.api.ratelimit import RateLimiter
from tally_recon.api.sse import parse_last_event_id, run_events
from tally_recon.api.views import (
    AuditView,
    ConfigView,
    RunStatusView,
    RunView,
    SampleView,
    audit_view,
    run_view,
)
from tally_recon.config import Settings
from tally_recon.errors import RunStateConflictError
from tally_recon.llm.budget import utc_midnight
from tally_recon.llm.replay import ReplayLLM
from tally_recon.persistence.db import SCHEMA_REVISION, schema_revision
from tally_recon.runtime import Runtime
from tally_recon.schemas.api import RunCreated
from tally_recon.schemas.common import DocumentType
from tally_recon.schemas.review import ApprovalDecision, DecisionChoice, DecisionInput

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
REVIEWER_COOKIE = "tr_reviewer"
_REVIEWER = re.compile(r"^anon-[0-9a-f]{10}$")
FALLBACK_SAMPLE = "08_multiple_issues"
BUDGET_NOTICE = (
    "Today's demo budget for live AI calls is used up, so this is a cached sample run "
    "instead of your upload. Please try again tomorrow."
)
READY_TIMEOUT_S = 2.0
DiscrepancyIdPath = Annotated[str, Field(pattern=r"^d_[0-9a-f]{16}$")]


def get_runtime(request: Request) -> Runtime:
    runtime: Runtime = request.app.state.runtime
    return runtime


def get_limiter(request: Request) -> RateLimiter:
    limiter: RateLimiter = request.app.state.limiter
    return limiter


RuntimeDep = Annotated[Runtime, Depends(get_runtime)]


async def existing_run(run_id: UUID, rt: RuntimeDep) -> UUID:
    await rt.store.get_run_status(run_id)  # raises RUN_NOT_FOUND before any streaming
    return run_id


RunId = Annotated[UUID, Depends(existing_run)]


def reviewer_id(request: Request, response: Response, rt: RuntimeDep) -> str:
    """An anonymous, per-browser reviewer id for the audit trail (no accounts in the demo)."""
    current = request.cookies.get(REVIEWER_COOKIE, "")
    if _REVIEWER.match(current):
        return current
    new = f"anon-{secrets.token_hex(5)}"
    response.set_cookie(
        REVIEWER_COOKIE,
        new,
        max_age=30 * 24 * 3600,
        httponly=True,
        samesite="strict",
        secure=rt.settings.public_base_url.startswith("https://"),
    )
    return new


def rate_limited(request: Request, limiter: Annotated[RateLimiter, Depends(get_limiter)]) -> None:
    limiter.hit(client_ip(request))


def build_router(settings: Settings) -> APIRouter:
    router = APIRouter()

    # -- health ---------------------------------------------------------------------------------
    @router.api_route("/healthz", methods=["GET", "HEAD"], include_in_schema=False)
    async def healthz() -> dict[str, str]:
        """Liveness only (no database). ``commit`` is public anyway: the repo is."""
        return {"status": "ok", "commit": settings.render_git_commit or "unknown"}

    @router.get("/readyz", include_in_schema=False)
    async def readyz(rt: RuntimeDep) -> JSONResponse:
        checks = {"database": "ok", "schema": "ok"}
        try:
            async with asyncio.timeout(READY_TIMEOUT_S), rt.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            if await schema_revision(rt.engine) != SCHEMA_REVISION:
                checks["schema"] = "not at head"
        except (SQLAlchemyError, OSError, TimeoutError):  # no detail leaks to the probe
            checks = {"database": "unreachable", "schema": "unknown"}
        ready = all(v == "ok" for v in checks.values())
        body = {"status": "ready" if ready else "not_ready", "checks": checks}
        return JSONResponse(body, status_code=200 if ready else 503)

    # -- page -----------------------------------------------------------------------------------
    @router.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    async def index(request: Request, rt: RuntimeDep) -> FileResponse:
        page = FileResponse(WEB_DIR / "index.html", media_type="text/html")
        # Set on the returned response itself: FastAPI drops headers that a dependency
        # sets on its injected Response when the endpoint returns a Response object.
        reviewer_id(request, page, rt)
        return page

    # -- metadata -------------------------------------------------------------------------------
    @router.get("/api/config")
    async def config(rt: RuntimeDep) -> ConfigView:
        return ConfigView(
            demo_mode=settings.demo_mode,
            live_llm=rt.live_llm,
            max_upload_bytes=settings.max_upload_bytes,
            max_pages=settings.max_pages,
            max_ocr_pages=settings.max_ocr_pages,
            rate_limit_runs_per_minute=settings.rate_limit_runs_per_minute,
        )

    @router.get("/api/samples")
    async def samples(rt: RuntimeDep) -> list[SampleView]:
        recorded = rt.llm.recorded_with if isinstance(rt.llm, ReplayLLM) else {}
        return [
            SampleView(**s.model_dump(), responses_recorded_with=recorded.get(s.id))
            for s in rt.samples.list()
        ]

    # -- runs -----------------------------------------------------------------------------------
    async def start_sample(rt: Runtime, sample_id: str, notice: str | None = None) -> RunCreated:
        sample = rt.samples.get(sample_id)
        submitted = await rt.service.submit(sample.uploads, sample=True)
        rt.service.start(submitted.run_id, sample.uploads, sample_id=sample_id)
        return RunCreated(
            run_id=submitted.run_id,
            status=submitted.status,
            reused=False,
            events_url=f"/api/runs/{submitted.run_id}/events",
            sample_id=sample_id,
            notice=notice,
        )

    @router.post(
        "/api/runs",
        status_code=202,  # body size: api.limits.BodyLimitMiddleware
        form_limits={"max_files": 3, "max_fields": 0},
        dependencies=[Depends(rate_limited)],
    )
    async def create_run(
        rt: RuntimeDep,
        invoice: UploadFile,
        purchase_order: UploadFile | None = None,
        goods_receipt: UploadFile | None = None,
    ) -> RunCreated:
        """Upload the documents (PDF or Word .docx). The invoice is required; a missing PO or GRN is
        itself reported as a finding."""
        if rt.live_llm and settings.demo_mode and FALLBACK_SAMPLE in rt.samples:
            spent = await rt.store.spend_since(utc_midnight(datetime.now(UTC)))
            if spent >= settings.daily_spend_cap_usd:
                return await start_sample(rt, FALLBACK_SAMPLE, BUDGET_NOTICE)
        files = {
            DocumentType.PURCHASE_ORDER: purchase_order,
            DocumentType.INVOICE: invoice,
            DocumentType.GOODS_RECEIPT: goods_receipt,
        }
        uploads = [
            Upload(doc_type, f.filename or doc_type.value, await f.read())
            for doc_type, f in files.items()
            if f is not None
        ]
        submitted = await rt.service.submit(uploads)
        if not submitted.reused:
            rt.service.start(submitted.run_id, uploads)
        return RunCreated(
            run_id=submitted.run_id,
            status=submitted.status,
            reused=submitted.reused,
            events_url=f"/api/runs/{submitted.run_id}/events",
        )

    @router.post(
        "/api/runs/samples/{sample_id}", status_code=202, dependencies=[Depends(rate_limited)]
    )
    async def create_sample_run(
        sample_id: Annotated[str, Field(pattern=r"^[a-z0-9_\-]{1,64}$")], rt: RuntimeDep
    ) -> RunCreated:
        """Run a curated sample. Its model responses are replayed from the cache."""
        return await start_sample(rt, sample_id)

    @router.get("/api/runs/{run_id}")
    async def get_run(run_id: RunId, rt: RuntimeDep) -> RunView:
        status = await rt.store.get_run_status(run_id)
        state = await rt.service.snapshot(run_id)
        return run_view(run_id, status, state, await rt.store.list_decisions(run_id))

    @router.get("/api/runs/{run_id}/events", response_class=EventSourceResponse)
    async def events(
        run_id: RunId,
        rt: RuntimeDep,
        last_event_id: Annotated[str | None, Header()] = None,
        after: Annotated[int | None, Query(ge=0)] = None,
    ) -> AsyncIterator[ServerSentEvent]:
        """The run timeline. Reconnect with ``Last-Event-ID`` (or ``?after=``) to resume."""
        async for event in run_events(
            rt.store,
            rt.notifier,
            run_id,
            after_seq=parse_last_event_id(last_event_id, after),
            max_duration_s=settings.sse_max_duration_s,
        ):
            yield event

    @router.put("/api/runs/{run_id}/decisions/{discrepancy_id}")
    async def put_decision(
        run_id: RunId,
        discrepancy_id: DiscrepancyIdPath,
        body: DecisionChoice,
        rt: RuntimeDep,
        reviewer: Annotated[str, Depends(reviewer_id)],
    ) -> ApprovalDecision:
        """Save (or replace) one decision. Nothing happens until finalize."""
        try:
            decision = DecisionInput(discrepancy_id=discrepancy_id, **body.model_dump())
        except ValidationError as exc:  # pragma: no cover - body already validated
            raise from_validation_error(exc) from None
        return await rt.service.record_decision(run_id, decision, reviewer=reviewer)

    @router.post("/api/runs/{run_id}/finalize", status_code=202)
    async def finalize(run_id: RunId, rt: RuntimeDep) -> RunStatusView:
        """Apply every decision and finish the run (vendor email draft, summary)."""
        await rt.service.begin_finalize(run_id)
        return RunStatusView(run_id=run_id, status=await rt.store.get_run_status(run_id))

    @router.post("/api/runs/{run_id}/cancel")
    async def cancel(
        run_id: RunId, rt: RuntimeDep, reviewer: Annotated[str, Depends(reviewer_id)]
    ) -> RunStatusView:
        if not await rt.service.cancel(run_id, actor=f"user:{reviewer}"):
            raise RunStateConflictError("nothing to cancel")
        return RunStatusView(run_id=run_id, status=await rt.store.get_run_status(run_id))

    @router.get("/api/runs/{run_id}/audit")
    async def audit(run_id: RunId, rt: RuntimeDep) -> AuditView:
        return audit_view(run_id, await rt.store.list_audit(run_id))

    return router
