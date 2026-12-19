"""The run timeline as Server-Sent Events.

The stream only *reads* persisted events, so it can be dropped and resumed at any time
without affecting the run: the browser reconnects with ``Last-Event-ID`` and receives
exactly the events after it. FastAPI sends keep-alive comments while it is idle.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from collections.abc import AsyncIterator, Callable
from uuid import UUID

from fastapi.sse import ServerSentEvent

from tally_recon.notify import EventNotifier
from tally_recon.persistence.store import Store
from tally_recon.schemas.run import RunEventType, RunStatus

FINAL_EVENTS = frozenset(
    {RunEventType.RUN_COMPLETED, RunEventType.RUN_FAILED, RunEventType.RUN_CANCELLED}
)
FINAL_STATUSES = frozenset(
    {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED, RunStatus.INTERRUPTED}
)
POLL_S = 5.0
"""Re-read the database at least this often even without a wake-up."""
RECONNECT_MS = 3000


_EVENT_ID = re.compile(r"[0-9]{1,18}")  # ASCII only: str.isdigit() accepts e.g. "²"


def parse_last_event_id(header: str | None, query: int | None) -> int:
    if query is not None:
        return max(query, 0)
    if header and _EVENT_ID.fullmatch(header.strip()):
        return int(header.strip())
    return 0


async def run_events(
    store: Store,
    notifier: EventNotifier,
    run_id: UUID,
    *,
    after_seq: int,
    max_duration_s: float,
    poll_s: float = POLL_S,
    clock: Callable[[], float] = time.monotonic,
) -> AsyncIterator[ServerSentEvent]:
    """Yield the run's events after ``after_seq``; end after a final event, or when the
    run is finished and quiet, or after ``max_duration_s`` (the browser reconnects)."""
    deadline = clock() + max_duration_s
    yield ServerSentEvent(comment="connected", retry=RECONNECT_MS)
    quiet_after_final = False
    while True:
        waiter = notifier.waiter(run_id)
        status = await store.get_run_status(run_id)
        events = await store.list_events(run_id, after_seq=after_seq)
        for event in events:
            yield ServerSentEvent(id=str(event.seq), event=event.type.value, data=event)
            after_seq = event.seq
            if event.type in FINAL_EVENTS:
                return
        if status in FINAL_STATUSES and not events:
            # The status is written just before its final event; allow one more read,
            # then stop (e.g. if that event write itself failed).
            if quiet_after_final:
                return
            quiet_after_final = True
        remaining = deadline - clock()
        if remaining <= 0:
            return
        timeout = min(poll_s, remaining, 1.0 if quiet_after_final else poll_s)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(waiter.wait(), timeout=timeout)
