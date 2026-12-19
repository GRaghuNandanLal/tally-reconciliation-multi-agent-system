"""Assembles the running system: database, store, model, graph and run service.

Used by the web app's lifespan and by ``scripts/record_demo_cache.py``, so both run
exactly the same pipeline.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncEngine

from tally_recon.agents.intake import limits_from
from tally_recon.config import LLMProvider, Settings
from tally_recon.graph.build import build_graph
from tally_recon.graph.checkpoint import open_checkpointer
from tally_recon.graph.nodes import Deps
from tally_recon.llm.base import StructuredLLM
from tally_recon.llm.client import create_llm
from tally_recon.llm.provider import ChatProvider
from tally_recon.llm.replay import ReplayLLM, ResponseCache
from tally_recon.notify import EventNotifier
from tally_recon.observability import LangfuseTracer, LogTracer, Tracer, create_tracer
from tally_recon.persistence.db import (
    connect_with_retry,
    create_engine,
    require_schema_at_head,
    session_factory,
)
from tally_recon.persistence.store import Store
from tally_recon.samples import SampleLibrary
from tally_recon.service import RunLimits, RunService


@dataclass(frozen=True)
class Runtime:
    settings: Settings
    engine: AsyncEngine
    store: Store
    service: RunService
    samples: SampleLibrary
    notifier: EventNotifier
    llm: StructuredLLM
    live_llm: bool
    """False when LLM_PROVIDER=mock: only cached sample responses are available."""


def build_tracer(settings: Settings) -> LogTracer | LangfuseTracer:
    public, secret = settings.langfuse_public_key, settings.langfuse_secret_key
    return create_tracer(
        host=settings.langfuse_host,
        public_key=public.get_secret_value() if public else None,
        secret_key=secret.get_secret_value() if secret else None,
    )


def build_llm(
    settings: Settings, store: Store, tracer: Tracer, *, provider: ChatProvider | None = None
) -> ReplayLLM:
    live = None
    if settings.llm_provider is LLMProvider.OPENAI:
        live = create_llm(settings, ledger=store, observers=[tracer.llm_call], provider=provider)
    cache = ResponseCache.load(settings.demo_cache_dir)
    return ReplayLLM(cache, live, pacing_s=settings.replay_pacing_s)


@asynccontextmanager
async def open_runtime(
    settings: Settings,
    *,
    llm: StructuredLLM | None = None,
    provider: ChatProvider | None = None,
    samples: SampleLibrary | None = None,
) -> AsyncIterator[Runtime]:
    """``llm`` replaces the whole model stack (the recorder, the evaluation); ``provider``
    replaces only the HTTP provider under the real resilience policy (tests); ``samples``
    replaces the demo sets loaded from ``settings.demo_dir`` (the evaluation's sets)."""
    url = settings.database_url.get_secret_value()
    engine = create_engine(url)
    tracer = build_tracer(settings)
    try:
        await connect_with_retry(
            engine, retries=settings.db_connect_retries, backoff_s=settings.db_connect_backoff_s
        )
        await require_schema_at_head(engine)
        notifier = EventNotifier()
        store = Store(session_factory(engine), on_event=notifier.notify)
        if samples is None:
            samples = SampleLibrary.load(settings.demo_dir)
        model = llm if llm is not None else build_llm(settings, store, tracer, provider=provider)
        live = settings.llm_provider is LLMProvider.OPENAI or llm is not None
        async with open_checkpointer(url) as checkpointer:
            deps = Deps(model, store, limits_from(settings), settings.tolerances, tracer, samples)
            service = RunService(
                build_graph(deps, checkpointer),
                store,
                limits=RunLimits.from_settings(settings),
                tracer=tracer,
            )
            await service.recover_after_restart()
            try:
                yield Runtime(settings, engine, store, service, samples, notifier, model, live)
            finally:
                await service.shutdown(settings.shutdown_grace_s)
    finally:
        await tracer.aclose()
        await engine.dispose()
