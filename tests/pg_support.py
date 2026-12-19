"""Run the database-backed tests on PostgreSQL instead of SQLite.

    TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/postgres uv run pytest

The URL names a *server* (its database is only used to connect). The suite migrates one
template database with the real Alembic migrations, then gives each test a fresh copy
(``CREATE DATABASE … TEMPLATE``, a file copy, so it is fast) and drops it afterwards. It
only ever creates and drops databases whose names start with ``tally_test_``, so pointing
it at a server that holds other data is safe, but CI uses a throwaway container anyway.
"""

from __future__ import annotations

import os
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
from alembic import command
from alembic.config import Config
from psycopg import sql
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parents[1]
ENV_VAR = "TEST_DATABASE_URL"
PREFIX = "tally_test_"


def server_url() -> str | None:
    return os.environ.get(ENV_VAR) or None


def _libpq(url: str, database: str) -> str:
    return (
        make_url(url)
        .set(drivername="postgresql", database=database)
        .render_as_string(hide_password=False)
    )


def app_url(server: str, database: str) -> str:
    """SQLAlchemy URL for one test database, with the app's async driver."""
    return (
        make_url(server)
        .set(drivername="postgresql+psycopg", database=database)
        .render_as_string(hide_password=False)
    )


@contextmanager
def _admin(server: str) -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    admin_db = make_url(server).database or "postgres"
    with psycopg.connect(_libpq(server, admin_db), autocommit=True) as conn:
        yield conn


def _drop(conn: psycopg.Connection[tuple[object, ...]], name: str) -> None:
    if not name.startswith(PREFIX):  # never drop anything this module did not create
        raise ValueError(f"refusing to drop {name!r}")
    conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


def create_template(server: str) -> str:
    """Create and migrate this session's template database; return its name."""
    name = f"{PREFIX}tpl_{secrets.token_hex(4)}"
    with _admin(server) as conn:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", app_url(server, name))
    command.upgrade(cfg, "head")
    return name


@contextmanager
def database_from(server: str, template: str) -> Iterator[str]:
    """A fresh database copied from the template, as an app URL; dropped afterwards."""
    name = f"{PREFIX}{secrets.token_hex(6)}"
    with _admin(server) as conn:
        conn.execute(
            sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(
                sql.Identifier(name), sql.Identifier(template)
            )
        )
    try:
        yield app_url(server, name)
    finally:
        with _admin(server) as conn:
            _drop(conn, name)


def drop_template(server: str, template: str) -> None:
    with _admin(server) as conn:
        _drop(conn, template)
