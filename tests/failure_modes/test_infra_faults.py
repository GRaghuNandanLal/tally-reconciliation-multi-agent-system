"""Database and configuration faults: retried where safe, surfaced cleanly otherwise,
and never leaking SQL, DSNs or secrets into errors."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from structlog.testing import capture_logs

from tally_recon.config import load_settings
from tally_recon.errors import (
    ConfigError,
    DatabaseUnavailableError,
    ErrorCode,
    PersistenceFailedError,
)
from tally_recon.persistence.db import connect_with_retry, create_engine, session_factory
from tally_recon.persistence.store import Store
from tally_recon.schemas.run import RunEventType, RunStatus
from tests.failure_modes.flaky_db import FlakySessions, bad_sql
from tests.fakes import FactfulLLM
from tests.support import PRICE, demo, open_service, run_to_pause, uploads


class Sleeps:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


@pytest.fixture
async def flaky(db_url: str) -> AsyncIterator[tuple[Store, FlakySessions, Sleeps]]:
    engine = create_engine(db_url)
    sessions = FlakySessions(session_factory(engine))
    sleeps = Sleeps()
    yield Store(sessions, retry_sleep=sleeps), sessions, sleeps  # type: ignore[arg-type]
    await engine.dispose()


# --------------------------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------------------------- #
@pytest.mark.covers(ErrorCode.DB_UNAVAILABLE)
async def test_dropped_connection_on_a_read_is_retried(flaky: Any) -> None:
    store, sessions, sleeps = flaky
    run_id = uuid4()
    await store.create_run(run_id, "key-1")
    sessions.fail(2, kind="read")
    assert await store.get_run_status(run_id) is RunStatus.RUNNING
    assert sleeps.calls == [0.05, 0.1]


@pytest.mark.covers(ErrorCode.DB_UNAVAILABLE)
async def test_outage_longer_than_the_retries_surfaces_without_details(flaky: Any) -> None:
    store, sessions, _ = flaky
    sessions.fail(3, kind="read")
    with pytest.raises(DatabaseUnavailableError) as exc:
        await store.get_run_status(uuid4())
    info = exc.value.to_info()
    assert info.message == "The service is temporarily unavailable. Please try again shortly."
    assert "SELECT" not in str(exc.value) and "server closed" not in str(exc.value)
    assert exc.value.retryable


@pytest.mark.covers(ErrorCode.DB_UNAVAILABLE)
async def test_appends_are_never_retried(flaky: Any) -> None:
    """A retried append whose first commit actually landed would write the record twice."""
    store, sessions, sleeps = flaky
    run_id = uuid4()
    await store.create_run(run_id, "key-1")
    sessions.fail(1, kind="write")
    with pytest.raises(DatabaseUnavailableError):
        await store.append_event(run_id, RunEventType.RUN_STARTED, "started")
    assert sleeps.calls == [] and await store.list_events(run_id) == []


@pytest.mark.covers(ErrorCode.DB_UNAVAILABLE)
async def test_database_outage_mid_run_fails_the_run_cleanly(db_url: str, flaky: Any) -> None:
    store, sessions, _ = flaky

    class OutageDuringExtraction(FactfulLLM):
        async def complete(self, request: Any) -> Any:
            response = await super().complete(request)
            sessions.fail(1, kind="write")  # the node's next write (its audit record) fails
            return response

    llm = OutageDuringExtraction(truth=demo(PRICE).truth)
    async with open_service(db_url, llm, store=store) as (svc, _):
        run_id, status = await run_to_pause(svc, PRICE)
        events = await store.list_events(run_id)
    assert status is RunStatus.FAILED
    assert events[-1].type is RunEventType.RUN_FAILED
    assert events[-1].error is not None and events[-1].error.code is ErrorCode.DB_UNAVAILABLE
    # The run is not stuck: the same documents can be submitted again.
    assert not (await svc.submit(uploads(PRICE))).reused


@pytest.mark.covers(ErrorCode.DB_UNAVAILABLE)
async def test_startup_gives_up_after_bounded_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps = Sleeps()
    monkeypatch.setattr("tally_recon.persistence.db.asyncio.sleep", sleeps)
    engine = create_async_engine("sqlite+aiosqlite:////nonexistent-dir/x/y.db")
    before = set(threading.enumerate())
    with capture_logs() as logs, pytest.raises(DatabaseUnavailableError, match="3 attempts"):
        await connect_with_retry(engine, retries=3, backoff_s=0.5)
    await engine.dispose()
    # After a failed connect, aiosqlite stops its worker thread without waiting for it. A
    # worker that outlives this test's event loop crashes, and the next test is blamed.
    for worker in set(threading.enumerate()) - before:
        if "_connection_worker_thread" in worker.name:
            await asyncio.to_thread(worker.join, 5)
    assert sleeps.calls == [0.5, 1.0]
    assert [e["attempt"] for e in logs if e["event"] == "db.connect_failed"] == [1, 2, 3]


@pytest.mark.covers(ErrorCode.PERSISTENCE_FAILED)
async def test_non_transient_database_errors_are_not_retried(flaky: Any) -> None:
    store, sessions, sleeps = flaky
    sessions.fail(1, kind="read", error=bad_sql)
    with pytest.raises(PersistenceFailedError) as exc:
        await store.get_run_status(uuid4())
    assert sleeps.calls == []
    assert "relation" not in str(exc.value) and "SELECT" not in str(exc.value)
    assert exc.value.to_info().message == "Something went wrong. Please try again later."


# --------------------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------------------- #
@pytest.mark.covers(ErrorCode.CONFIG_INVALID)
def test_missing_openai_settings_fail_fast_listing_every_problem() -> None:
    with pytest.raises(ConfigError) as exc:
        load_settings(_env_file=None, llm_provider="openai", openai_api_key=None)
    for name in ("OPENAI_API_KEY", "LLM_INPUT_PRICE_PER_MTOK_USD"):
        assert name in exc.value.detail


@pytest.mark.covers(ErrorCode.CONFIG_INVALID)
def test_config_errors_never_echo_secret_values() -> None:
    with pytest.raises(ConfigError) as exc:
        load_settings(
            _env_file=None,
            app_env="production",
            llm_provider="openai",
            openai_api_key="sk-live-hunter2hunter2",
            database_url="sqlite+aiosqlite:///./x.db",
            run_timeout_s="not-a-number",
        )
    detail = exc.value.detail
    assert "RUN_TIMEOUT_S" in detail
    assert "hunter2" not in detail and "not-a-number" not in detail
