"""Wakes live event streams when a run's event is committed (single process, D8).

Streams never rely on this for correctness: they always re-read the database after
waking *or timing out*, so a missed wake-up only delays an event by one poll interval.
"""

from __future__ import annotations

import asyncio
import weakref
from uuid import UUID


class EventNotifier:
    def __init__(self) -> None:
        self._events: weakref.WeakValueDictionary[UUID, asyncio.Event] = (
            weakref.WeakValueDictionary()
        )

    def waiter(self, run_id: UUID) -> asyncio.Event:
        """Take this *before* reading the database, then wait on it if nothing was new:
        an event committed after the read sets it, so no wake-up is lost."""
        event = self._events.get(run_id)
        if event is None:
            event = asyncio.Event()
            self._events[run_id] = event
        return event

    def notify(self, run_id: UUID) -> None:
        event = self._events.pop(run_id, None)
        if event is not None:
            event.set()
