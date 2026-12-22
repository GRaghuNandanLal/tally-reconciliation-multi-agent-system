"""Shared helpers for tests that drive the full graph through ``RunService``."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import cache
from uuid import UUID

from datagen.build import BuiltSet, build_set
from generate_data import DEFAULT_SEED, DEMO_SPECS
from tally_recon.agents.intake import Upload
from tally_recon.audit import verify_chain
from tally_recon.documents.base import DocumentLimits
from tally_recon.errors import ErrorCode
from tally_recon.graph.build import build_graph
from tally_recon.graph.checkpoint import open_checkpointer
from tally_recon.graph.nodes import Deps
from tally_recon.llm.base import StructuredLLM
from tally_recon.observability import LogTracer, Tracer
from tally_recon.persistence.db import create_engine, session_factory
from tally_recon.persistence.store import Store
from tally_recon.schemas.common import DocumentType
from tally_recon.schemas.matching import DiscrepancyType, MatchTolerances
from tally_recon.schemas.review import DecisionInput, ReviewerChoice, ReviewItemStatus
from tally_recon.schemas.run import RunEventType, RunState, RunStatus
from tally_recon.service import RunLimits, RunService

LIMITS = DocumentLimits(max_bytes=5_000_000, max_pages=10, max_chars=200_000)
CLEAN, PRICE, SHORT, DUPLICATE, MISSING_GRN, NOT_ON_PO, INJECTION, MULTI = range(8)


@cache
def demo(index: int) -> BuiltSet:
    return build_set(DEMO_SPECS[index][0], DEFAULT_SEED)


def uploads(index: int, **replace: bytes) -> list[Upload]:
    """The demo set's PDFs; ``replace`` swaps a slot's bytes (e.g. ``invoice=b"..."``)."""
    built = demo(index)
    return [
        Upload(
            doc_type=DocumentType(slot),
            filename=name,
            data=replace.get(slot, built.files[name]),
        )
        for slot, name in built.truth.files.items()
    ]


@asynccontextmanager
async def open_service(
    db_url: str,
    llm: StructuredLLM,
    *,
    limits: DocumentLimits = LIMITS,
    run_limits: RunLimits | None = None,
    tracer: Tracer | None = None,
    store: Store | None = None,
) -> AsyncIterator[tuple[RunService, Store]]:
    engine = create_engine(db_url)
    store = store or Store(session_factory(engine))
    tracer = tracer or LogTracer()
    try:
        async with open_checkpointer(db_url) as checkpointer:
            deps = Deps(llm, store, limits, MatchTolerances(), tracer)
            graph = build_graph(deps, checkpointer)
            yield RunService(graph, store, limits=run_limits, tracer=tracer), store
    finally:
        await engine.dispose()


async def run_to_pause(svc: RunService, index: int, **replace: bytes) -> tuple[UUID, RunStatus]:
    submitted = await svc.submit(uploads(index, **replace))
    return submitted.run_id, await svc.execute(submitted.run_id, uploads(index, **replace))


async def decide_all(
    svc: RunService, run_id: UUID, choice: ReviewerChoice = ReviewerChoice.APPROVE, **kw: object
) -> None:
    for item in (await svc.get_state(run_id)).review_items:
        decision = DecisionInput(discrepancy_id=item.discrepancy.id, choice=choice, **kw)  # type: ignore[arg-type]
        await svc.record_decision(run_id, decision, reviewer="anon-7f3a")


async def event_types(store: Store, run_id: UUID) -> list[RunEventType]:
    return [e.type for e in await store.list_events(run_id)]


async def assert_audit_intact(store: Store, run_id: UUID) -> list[str]:
    records = await store.list_audit(run_id)
    assert verify_chain(records) is None
    return [f"{r.node}:{r.action}" for r in records]


def assert_all_documents_failed_with(state: RunState, code: ErrorCode) -> None:
    """Every extraction failed with ``code`` and every resulting item is for a human."""
    assert len(state.extractions) == 3
    assert {o.error.code for o in state.extractions.values() if o.error} == {code}
    assert all(o.document is None for o in state.extractions.values())
    assert state.review_items, "failed documents must still reach the reviewer"
    for item in state.review_items:
        assert item.discrepancy.type is DiscrepancyType.PROCESSING_FAILED
        facts = {f.key: f.value for f in item.discrepancy.facts}
        assert facts["error_code"] == code.value
        assert item.status is ReviewItemStatus.NEEDS_HUMAN_REVIEW
