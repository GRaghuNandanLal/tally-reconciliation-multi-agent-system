"""LangGraph checkpointer: SQLite locally, PostgreSQL in production, same database as the app.

Checkpoints are deserialized with an explicit allowlist of this project's schema types
(LangGraph otherwise warns and, in strict mode, refuses unknown types): a tampered
checkpoint cannot instantiate arbitrary classes.
"""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from enum import Enum
from types import ModuleType

import aiosqlite
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel
from sqlalchemy.engine import make_url

from tally_recon import errors
from tally_recon.persistence.db import is_sqlite, sqlite_path
from tally_recon.schemas import common, documents, llm, matching, review, run

SCHEMA_MODULES: tuple[ModuleType, ...] = (common, documents, llm, matching, review, run, errors)


def schema_types() -> list[type]:
    """Every Pydantic model and enum defined in the schema modules."""
    found: list[type] = []
    for module in SCHEMA_MODULES:
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if obj.__module__ == module.__name__ and issubclass(obj, (BaseModel, Enum)):
                found.append(obj)
    return found


def serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=schema_types())


CHECKPOINTER_TABLES = frozenset(
    {
        # SQLite saver
        "checkpoints",
        "writes",
        # PostgreSQL saver
        "checkpoint_migrations",
        "checkpoint_blobs",
        "checkpoint_writes",
    }
)
"""Tables LangGraph's savers create and migrate themselves, in the app's database.
Alembic must never manage them (see ``migrations/env.py``)."""


def postgres_dsn(url: str) -> str:
    """SQLAlchemy URL (``postgresql+psycopg://``) to a libpq DSN for the checkpointer."""
    return make_url(url).set(drivername="postgresql").render_as_string(hide_password=False)


@asynccontextmanager
async def open_checkpointer(database_url: str) -> AsyncIterator[BaseCheckpointSaver[str]]:
    if is_sqlite(database_url):
        async with aiosqlite.connect(sqlite_path(database_url)) as conn:
            saver = AsyncSqliteSaver(conn, serde=serializer())
            await saver.setup()
            yield saver
    else:
        async with AsyncPostgresSaver.from_conn_string(
            postgres_dsn(database_url), serde=serializer()
        ) as pg_saver:
            await pg_saver.setup()
            yield pg_saver
