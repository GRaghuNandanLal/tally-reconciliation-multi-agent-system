from __future__ import annotations

import shutil
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

from datagen.build import BuiltSet, build_set
from generate_data import DEFAULT_SEED, DEMO_SPECS, eval_specs
from tally_recon.persistence.db import create_engine, session_factory
from tally_recon.persistence.store import Store
from tests import pg_support
from tests.http_support import Api, SettingsFactory, serve, settings_factory

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def all_sets() -> list[BuiltSet]:
    """All 108 generated sets (100 eval + 8 demo), built in memory from the default seed."""
    specs = eval_specs(100, DEFAULT_SEED) + [spec for spec, _, _ in DEMO_SPECS]
    return [build_set(spec, DEFAULT_SEED) for spec in specs]


# --------------------------------------------------------------------------- #
# Database: the real Alembic migration, applied once, copied per test.
# SQLite by default; PostgreSQL when TEST_DATABASE_URL is set (tests/pg_support.py).
# --------------------------------------------------------------------------- #
def pytest_report_header() -> str:
    using = f"postgresql ({pg_support.ENV_VAR})" if pg_support.server_url() else "sqlite"
    return f"database: {using}"


@pytest.fixture(scope="session")
def migrated_template(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """A migrated template: a SQLite file path, or a PostgreSQL database name."""
    server = pg_support.server_url()
    if server is not None:
        name = pg_support.create_template(server)
        yield name
        pg_support.drop_template(server, name)
        return
    path = tmp_path_factory.mktemp("db") / "template.db"
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite+aiosqlite:///{path}")
    command.upgrade(cfg, "head")
    yield str(path)


@pytest.fixture
def db_url(tmp_path: Path, migrated_template: str) -> Iterator[str]:
    server = pg_support.server_url()
    if server is not None:
        with pg_support.database_from(server, migrated_template) as url:
            yield url
        return
    path = tmp_path / "app.db"
    shutil.copyfile(migrated_template, path)
    yield f"sqlite+aiosqlite:///{path}"


def is_postgres(url: str) -> bool:
    return url.startswith("postgresql")


@pytest.fixture
async def store(db_url: str) -> AsyncIterator[Store]:
    engine = create_engine(db_url)
    yield Store(session_factory(engine))
    await engine.dispose()


# --------------------------------------------------------------------------- #
# HTTP: the real app in-process (tests/http_support.py)
# --------------------------------------------------------------------------- #
@pytest.fixture
def make_settings(db_url: str) -> SettingsFactory:
    return settings_factory(db_url)


@pytest.fixture
async def api(make_settings: SettingsFactory) -> AsyncIterator[Api]:
    async with serve(make_settings()) as running:
        yield running
