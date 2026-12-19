"""A session factory that injects driver errors in front of a real database."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

from sqlalchemy.exc import OperationalError, ProgrammingError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

Kind = Literal["read", "write", "any"]


def dropped_connection() -> OperationalError:
    return OperationalError("SELECT 1", {}, Exception("server closed the connection"))


def bad_sql() -> ProgrammingError:
    return ProgrammingError("SELECT * FROM runs", {}, Exception("relation does not exist"))


@dataclass
class FlakySessions:
    """Delegates to a real ``async_sessionmaker``; the next ``failures`` session
    openings of the given kind raise ``error`` (reads use ``()``, writes ``.begin()``)."""

    real: async_sessionmaker[AsyncSession]
    failures: int = 0
    kind: Kind = "any"
    error: Any = field(default=dropped_connection)
    opened: dict[str, int] = field(default_factory=lambda: {"read": 0, "write": 0})

    def fail(self, times: int, *, kind: Kind = "any", error: Any = dropped_connection) -> None:
        self.failures, self.kind, self.error = times, kind, error

    def _maybe_fail(self, kind: Literal["read", "write"]) -> None:
        self.opened[kind] += 1
        if self.failures and self.kind in (kind, "any"):
            self.failures -= 1
            exc: SQLAlchemyError = self.error()
            raise exc

    @asynccontextmanager
    async def __call__(self) -> AsyncIterator[AsyncSession]:
        self._maybe_fail("read")
        async with self.real() as session:
            yield session

    @asynccontextmanager
    async def begin(self) -> AsyncIterator[AsyncSession]:
        self._maybe_fail("write")
        async with self.real.begin() as session:
            yield session
