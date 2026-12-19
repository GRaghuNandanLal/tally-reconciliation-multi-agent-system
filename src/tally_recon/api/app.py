"""The FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from tally_recon.api.errors import install_error_handlers
from tally_recon.api.limits import BodyLimitMiddleware, upload_body_limit
from tally_recon.api.middleware import RequestContextMiddleware
from tally_recon.api.ratelimit import RateLimiter
from tally_recon.api.routes import WEB_DIR, build_router
from tally_recon.config import Settings
from tally_recon.llm.base import StructuredLLM
from tally_recon.llm.provider import ChatProvider
from tally_recon.runtime import open_runtime

log = structlog.get_logger(__name__)


def create_app(
    settings: Settings,
    *,
    llm: StructuredLLM | None = None,
    provider: ChatProvider | None = None,
) -> FastAPI:
    """``llm``/``provider`` are test seams (see ``runtime.open_runtime``)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with open_runtime(settings, llm=llm, provider=provider) as runtime:
            app.state.runtime = runtime
            app.state.limiter = RateLimiter(settings.rate_limit_runs_per_minute)
            log.info(
                "app.ready",
                env=settings.app_env.value,
                live_llm=runtime.live_llm,
                samples=len(runtime.samples.list()),
            )
            yield
            log.info("app.stopping", active_runs=runtime.service.active_runs)
        log.info("app.stopped")

    app = FastAPI(
        title="Tally Reconciliation",
        version="1.0",
        lifespan=lifespan,
        docs_url=None,  # the strict CSP blocks the CDN-hosted docs UI; the schema stays public
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    install_error_handlers(app)
    # Innermost first: the body limit answers inside the request context (request id,
    # security headers) and before CORS, so even a refused upload is a normal response.
    app.add_middleware(
        BodyLimitMiddleware, limits={("POST", "/api/runs"): upload_body_limit(settings)}
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.public_base_url],
        allow_methods=["GET", "POST", "PUT"],
        allow_headers=["Content-Type", "Last-Event-ID", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )
    app.add_middleware(
        RequestContextMiddleware, https=settings.public_base_url.startswith("https://")
    )
    app.include_router(build_router(settings))
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app
