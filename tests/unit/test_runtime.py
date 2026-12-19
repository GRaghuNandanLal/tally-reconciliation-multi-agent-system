"""Assembly and lifecycle: schema check at startup, graceful shutdown, the entry point."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from pydantic import BaseModel
from sqlalchemy import inspect

from tally_recon import __main__ as entry
from tally_recon.errors import ConfigError
from tally_recon.graph.checkpoint import CHECKPOINTER_TABLES, open_checkpointer
from tally_recon.llm.base import LLMRequest, LLMResponse
from tally_recon.observability import LangfuseTracer, LogTracer
from tally_recon.persistence.db import SCHEMA_REVISION, create_engine, session_factory
from tally_recon.persistence.store import Store
from tally_recon.runtime import build_tracer, open_runtime
from tally_recon.schemas.run import RunStatus
from tally_recon.service import RESTART_MESSAGE
from tests.http_support import ROOT, SettingsFactory
from tests.support import PRICE, uploads


def test_schema_revision_constant_is_the_alembic_head() -> None:
    script = ScriptDirectory.from_config(Config(str(ROOT / "alembic.ini")))
    assert script.get_current_head() == SCHEMA_REVISION


async def test_startup_refuses_an_unmigrated_database(
    make_settings: SettingsFactory, tmp_path: Path
) -> None:
    settings = make_settings(database_url=f"sqlite+aiosqlite:///{tmp_path / 'empty.db'}")
    with pytest.raises(ConfigError, match="alembic upgrade head"):
        async with open_runtime(settings):
            pytest.fail("must not start")


class Stuck:
    """A model call that never returns, until cancelled."""

    model_name = "stuck"

    def __init__(self) -> None:
        self.entered = asyncio.Event()

    async def complete[T: BaseModel](self, request: LLMRequest[T]) -> LLMResponse[T]:
        self.entered.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


async def test_shutdown_marks_in_flight_runs_interrupted(
    make_settings: SettingsFactory, db_url: str
) -> None:
    llm = Stuck()
    async with open_runtime(make_settings(), llm=llm) as rt:
        submitted = await rt.service.submit(uploads(PRICE))
        rt.service.start(submitted.run_id, uploads(PRICE))
        await asyncio.wait_for(llm.entered.wait(), timeout=10)
        assert rt.service.active_runs == 1
    # the runtime has shut down; read what it left behind
    engine = create_engine(db_url)
    try:
        store = Store(session_factory(engine))
        assert await store.get_run_status(submitted.run_id) is RunStatus.INTERRUPTED
        events = await store.list_events(submitted.run_id)
        assert events[-1].message == RESTART_MESSAGE
        audit = await store.list_audit(submitted.run_id)
        assert audit[-1].action == "interrupted"
    finally:
        await engine.dispose()


def test_tracer_is_langfuse_only_with_both_keys(make_settings: SettingsFactory) -> None:
    assert isinstance(build_tracer(make_settings()), LogTracer)
    keyed = make_settings(langfuse_public_key="pk-lf-test", langfuse_secret_key="sk-lf-test")
    assert isinstance(build_tracer(keyed), LangfuseTracer)


# --------------------------------------------------------------------------- #
# python -m tally_recon
# --------------------------------------------------------------------------- #
def test_entry_point_exits_1_with_one_line_on_bad_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(ROOT / "tests")  # no .env here
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_MODEL", "")
    monkeypatch.setattr(entry.uvicorn, "run", lambda *a, **k: pytest.fail("must not serve"))
    assert entry.main() == 1
    err = capsys.readouterr().err
    assert err.startswith("CONFIG_INVALID: ")
    assert "OPENAI_API_KEY is required" in err
    assert err.count("\n") == 1


def test_entry_point_serves_behind_trusted_proxies_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT / "tests")
    for name, value in {
        "LLM_PROVIDER": "mock",
        "PORT": "8123",
        "TRUSTED_PROXY_IPS": "10.0.0.1",
        "SHUTDOWN_GRACE_S": "7",
    }.items():
        monkeypatch.setenv(name, value)
    served: dict[str, Any] = {}
    monkeypatch.setattr(entry.uvicorn, "run", lambda app, **kw: served.update(kw, app=app))
    monkeypatch.setattr(entry, "configure_logging", lambda *a, **k: None)
    assert entry.main() == 0
    assert served["port"] == 8123
    assert served["proxy_headers"] is True
    assert served["forwarded_allow_ips"] == "10.0.0.1"
    assert served["timeout_graceful_shutdown"] == 12
    assert served["access_log"] is False


def test_alembic_leaves_the_checkpointer_tables_alone(db_url: str) -> None:
    """Autogenerate must never propose dropping LangGraph's tables (paused runs)."""

    async def create_checkpointer_tables() -> list[str]:
        async with open_checkpointer(db_url) as saver:
            await saver.setup()  # type: ignore[attr-defined]
        engine = create_engine(db_url)
        try:
            async with engine.connect() as conn:
                return await conn.run_sync(lambda sync: inspect(sync).get_table_names())
        finally:
            await engine.dispose()

    tables = asyncio.run(create_checkpointer_tables())
    assert set(tables) & CHECKPOINTER_TABLES  # SQLite and PostgreSQL savers name them differently
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.check(cfg)  # raises AutogenerateDiffsDetected on any difference
