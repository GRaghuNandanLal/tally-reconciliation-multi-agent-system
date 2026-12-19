"""Alembic environment: async engine, URL from validated settings (or ``-x url=...``)."""

from __future__ import annotations

import asyncio

from alembic import context
from sqlalchemy.engine import Connection

from tally_recon.graph.checkpoint import CHECKPOINTER_TABLES
from tally_recon.persistence.db import create_engine
from tally_recon.persistence.models import Base

config = context.config
target_metadata = Base.metadata


def include_name(name: str | None, type_: str, _parent_names: object) -> bool:
    """Leave LangGraph's checkpoint tables alone: they share the database, but their
    saver creates and migrates them. Without this, autogenerate would propose dropping
    them, and with them every run that is paused for approval."""
    return not (type_ == "table" and name in CHECKPOINTER_TABLES)


def _url() -> str:
    explicit = context.get_x_argument(as_dictionary=True).get("url") or config.get_main_option(
        "sqlalchemy.url"
    )
    if explicit:
        return explicit
    from tally_recon.config import load_settings  # validated config, fails fast

    return load_settings().database_url.get_secret_value()


def _configure(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=connection.dialect.name == "sqlite",
        compare_type=True,
        include_name=include_name,
    )
    with context.begin_transaction():
        context.run_migrations()


async def _run_online() -> None:
    engine = create_engine(_url())
    try:
        async with engine.connect() as connection:
            await connection.run_sync(_configure)
            await connection.commit()
    finally:
        await engine.dispose()


if context.is_offline_mode():
    context.configure(url=_url(), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    asyncio.run(_run_online())
