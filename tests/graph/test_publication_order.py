"""A published status or event never runs ahead of the state it describes.

Clients act on them at once: the UI re-reads the run when ``awaiting_approval`` arrives,
and a reviewer can send a decision as soon as the status allows it. Both read the
checkpoint, so it must already hold the review items (or the final summary).
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from tally_recon.persistence.db import create_engine, session_factory
from tally_recon.persistence.store import Store
from tally_recon.schemas.run import RunEventType, RunStatus
from tally_recon.service import RunService
from tests.fakes import FactfulLLM
from tests.support import MULTI, decide_all, demo, open_service, uploads


class Observing(Store):
    """Reads the run's state at the instant a client-facing status or event is written."""

    service: RunService | None = None
    seen: list[tuple[str, int, str | None]]

    async def _look(self, label: str, run_id: UUID) -> None:
        assert self.service is not None
        state = await self.service.snapshot(run_id)
        assert state is not None
        self.seen.append((label, len(state.review_items), state.summary))

    async def set_run_status(self, run_id: UUID, status: RunStatus, *a: Any, **k: Any) -> None:
        await super().set_run_status(run_id, status, *a, **k)
        if status in (RunStatus.AWAITING_APPROVAL, RunStatus.COMPLETED):
            await self._look(f"status:{status.value}", run_id)

    async def append_event(self, run_id: UUID, type_: RunEventType, *a: Any, **k: Any) -> Any:
        event = await super().append_event(run_id, type_, *a, **k)
        if type_ in (RunEventType.AWAITING_APPROVAL, RunEventType.RUN_COMPLETED):
            await self._look(f"event:{type_.value}", run_id)
        return event


async def test_status_and_events_are_published_after_the_checkpoint(db_url: str) -> None:
    engine = create_engine(db_url)
    store = Observing(session_factory(engine))
    store.seen = []
    try:
        async with open_service(db_url, FactfulLLM(truth=demo(MULTI).truth), store=store) as (
            svc,
            _,
        ):
            store.service = svc
            submitted = await svc.submit(uploads(MULTI))
            status = await svc.execute(submitted.run_id, uploads(MULTI))
            assert status is RunStatus.AWAITING_APPROVAL
            await decide_all(svc, submitted.run_id)
            assert await svc.finalize(submitted.run_id) is RunStatus.COMPLETED
    finally:
        await engine.dispose()

    labels = [label for label, _, _ in store.seen]
    assert labels == [
        "status:awaiting_approval",
        "event:awaiting_approval",
        "status:completed",
        "event:run_completed",
    ]
    for label, items, summary in store.seen:
        assert items == 3, f"{label} was visible before the review items were checkpointed"
        if "completed" in label:
            assert summary, f"{label} was visible before the summary was checkpointed"
