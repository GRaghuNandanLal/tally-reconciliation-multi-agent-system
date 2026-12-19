"""Database engine, startup connection retries and error mapping."""

from __future__ import annotations

import asyncio
import functools
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Concatenate, Protocol

import structlog
from sqlalchemy import event, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import (
    DBAPIError,
    IntegrityError,
    InterfaceError,
    OperationalError,
    SQLAlchemyError,
)
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from tally_recon.errors import ConfigError, DatabaseUnavailableError, PersistenceFailedError

log = structlog.get_logger(__name__)


def is_sqlite(url: str) -> bool:
    return make_url(url).get_backend_name() == "sqlite"


def sqlite_path(url: str) -> str:
    """Filesystem path of a SQLite URL (used by the LangGraph checkpointer)."""
    database = make_url(url).database
    if not database:
        raise ValueError("SQLite URL has no database path")
    return database


def create_engine(url: str) -> AsyncEngine:
    if is_sqlite(url):
        database = sqlite_path(url)
        if database != ":memory:":
            Path(database).parent.mkdir(parents=True, exist_ok=True)
        engine = create_async_engine(url)

        @event.listens_for(engine.sync_engine, "connect")
        def _sqlite_pragmas(dbapi_connection: object, _record: object) -> None:
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

        return engine
    return create_async_engine(url, pool_pre_ping=True)


def session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


async def connect_with_retry(engine: AsyncEngine, *, retries: int, backoff_s: float) -> None:
    """Startup check: ``SELECT 1`` with exponential backoff, else ``DB_UNAVAILABLE``."""
    for attempt in range(1, retries + 1):
        try:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
        except (OperationalError, InterfaceError, OSError) as exc:
            log.warning(
                "db.connect_failed", attempt=attempt, retries=retries, error=type(exc).__name__
            )
            if attempt == retries:
                raise DatabaseUnavailableError(f"gave up after {retries} attempts") from None
            await asyncio.sleep(backoff_s * 2 ** (attempt - 1))
        else:
            return


SCHEMA_REVISION = "0002"
"""The Alembic head this code expects (a test keeps it equal to ``migrations/``)."""


async def schema_revision(engine: AsyncEngine) -> str | None:
    """The database's Alembic revision, or None if it was never migrated."""
    async with db_errors(), engine.connect() as conn:
        try:
            value = await conn.scalar(text("SELECT version_num FROM alembic_version"))
        except (OperationalError, DBAPIError) as exc:
            if "alembic_version" in str(exc.orig):
                return None
            raise
        return None if value is None else str(value)


async def require_schema_at_head(engine: AsyncEngine) -> None:
    """Startup check. Migrations run as a deploy step, never from the app."""
    found = await schema_revision(engine)
    if found != SCHEMA_REVISION:
        raise ConfigError(
            f"database schema is at {found or 'nothing'}, expected {SCHEMA_REVISION}: "
            "run `alembic upgrade head`"
        )


@asynccontextmanager
async def db_errors() -> AsyncIterator[None]:
    """Translate driver errors into the app taxonomy (no SQL or DSN leaks upwards).

    ``IntegrityError`` passes through: callers use it for idempotency races.
    """
    try:
        yield
    except IntegrityError:
        raise
    except (OperationalError, InterfaceError) as exc:
        raise DatabaseUnavailableError(type(exc).__name__) from None
    except (DBAPIError, SQLAlchemyError) as exc:
        raise PersistenceFailedError(type(exc).__name__) from None


TRANSIENT_RETRIES = 3
TRANSIENT_BACKOFF_S = 0.05


class _HasRetrySleep(Protocol):
    retry_sleep: Callable[[float], Awaitable[None]]


def idempotent[S: _HasRetrySleep, **P, T](
    method: Callable[Concatenate[S, P], Coroutine[Any, Any, T]],
) -> Callable[Concatenate[S, P], Coroutine[Any, Any, T]]:
    """Retry a *safe-to-repeat* store operation on ``DB_UNAVAILABLE`` (a dropped
    connection, a failover): 3 attempts, 50 ms then 100 ms apart.

    Only reads and upserts carry this decorator. Appends (audit records, events, LLM
    calls) and run creation are not retried: if a commit's outcome is unknown, repeating
    it could write twice, so the failure surfaces instead.
    """

    @functools.wraps(method)
    async def wrapper(self: S, /, *args: P.args, **kwargs: P.kwargs) -> T:
        for attempt in range(1, TRANSIENT_RETRIES + 1):
            try:
                return await method(self, *args, **kwargs)
            except DatabaseUnavailableError:
                if attempt == TRANSIENT_RETRIES:
                    raise
                log.warning("db.retry", operation=method.__name__, attempt=attempt)
                await self.retry_sleep(TRANSIENT_BACKOFF_S * 2 ** (attempt - 1))
        raise AssertionError("unreachable")  # pragma: no cover

    return wrapper
