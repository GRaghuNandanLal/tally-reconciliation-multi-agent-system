"""The live timeline: Server-Sent Events that can be dropped and resumed at any point."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import UUID, uuid4

from fastapi.sse import ServerSentEvent

from tally_recon.api.sse import parse_last_event_id, run_events
from tally_recon.schemas.run import RunEventType, RunStatus
from tests.http_support import Api, SettingsFactory, serve


def parse_stream(text: str) -> tuple[list[str], list[dict[str, Any]]]:
    """(comment and retry lines, events) from a raw text/event-stream body."""
    meta: list[str] = []
    events: list[dict[str, Any]] = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            if line.startswith(":") or line.startswith("retry:"):
                meta.append(line)
                continue
            name, _, value = line.partition(":")
            fields[name] = value.removeprefix(" ")
        if "data" in fields:
            events.append(
                {"id": int(fields["id"]), "event": fields["event"], **json.loads(fields["data"])}
            )
    return meta, events


async def completed_run(api: Api) -> str:
    run_id: str = (await api.client.post("/api/runs/samples/01_clean_match")).json()["run_id"]
    await api.wait_for(run_id, "completed")
    return run_id


async def test_stream_replays_the_whole_timeline_and_ends_after_the_final_event(api: Api) -> None:
    run_id = await completed_run(api)
    response = await api.client.get(f"/api/runs/{run_id}/events")
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"  # the SSE convention
    meta, events = parse_stream(response.text)

    assert meta[:2] == [": connected", "retry: 3000"]
    assert [e["id"] for e in events] == list(range(1, len(events) + 1))
    assert [e["id"] for e in events] == [e["seq"] for e in events]
    assert events[0]["event"] == "run_started"
    assert events[-1]["event"] == "run_completed"
    assert {e["event"] for e in events} >= {"node_started", "node_completed"}


async def test_reconnect_resumes_after_last_event_id(api: Api) -> None:
    run_id = await completed_run(api)
    _, everything = parse_stream((await api.client.get(f"/api/runs/{run_id}/events")).text)

    by_header = await api.client.get(f"/api/runs/{run_id}/events", headers={"Last-Event-ID": "4"})
    by_query = await api.client.get(f"/api/runs/{run_id}/events?after=4")
    for response in (by_header, by_query):
        _, resumed = parse_stream(response.text)
        assert resumed == everything[4:]


async def test_stream_of_a_paused_run_ends_at_the_maximum_duration(
    make_settings: SettingsFactory,
) -> None:
    async with serve(make_settings(sse_max_duration_s=0.3)) as api:
        run = await api.sample_to_review()
        response = await api.client.get(f"/api/runs/{run['run_id']}/events")
    _, events = parse_stream(response.text)
    assert events[-1]["event"] == "awaiting_approval"  # the browser reconnects from here


def test_last_event_id_parsing() -> None:
    assert parse_last_event_id(None, None) == 0
    assert parse_last_event_id(" 12 ", None) == 12
    assert parse_last_event_id("12", 3) == 3  # the explicit query wins
    for junk in ("", "-1", "1e3", "abc", "\u00b2", "\uff11\uff12", "9" * 19):
        assert parse_last_event_id(junk, None) == 0


async def test_a_committed_event_wakes_a_waiting_stream_at_once(api: Api) -> None:
    run = await api.sample_to_review()
    rt, run_id = api.runtime, run["run_id"]
    last = (await rt.store.list_events(UUID(run_id)))[-1].seq
    stream = run_events(
        rt.store, rt.notifier, UUID(run_id), after_seq=last, max_duration_s=30, poll_s=30
    )
    connected = await anext(stream)
    assert connected.comment == "connected"
    pending = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(0.05)
    assert not pending.done()

    await rt.store.append_event(UUID(run_id), RunEventType.DECISION_RECORDED, "late")
    event: ServerSentEvent = await asyncio.wait_for(pending, timeout=2)  # far below poll_s
    assert event.event == "decision_recorded"
    assert event.id == str(last + 1)
    await stream.aclose()


async def test_finished_run_without_a_final_event_still_ends(api: Api) -> None:
    """If writing the final event itself failed, the stream must not hang forever."""
    store = api.runtime.store
    run_id = uuid4()
    await store.create_run(run_id, "k" * 64)
    await store.set_run_status(run_id, RunStatus.FAILED)
    stream = run_events(store, api.runtime.notifier, run_id, after_seq=0, max_duration_s=30)
    items = await asyncio.wait_for(_collect(stream), timeout=5)
    assert [i.comment for i in items] == ["connected"]


async def test_zero_duration_reads_once_and_ends(api: Api) -> None:
    run = await api.sample_to_review()
    stream = run_events(
        api.runtime.store, api.runtime.notifier, UUID(run["run_id"]), after_seq=0, max_duration_s=0
    )
    items = await asyncio.wait_for(_collect(stream), timeout=5)
    assert items[0].comment == "connected"
    assert items[-1].event == "awaiting_approval"


async def _collect(stream: Any) -> list[ServerSentEvent]:
    return [item async for item in stream]
