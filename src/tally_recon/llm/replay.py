"""Recorded model responses ("cassettes") for the curated demo samples.

Decision D6: sample runs replay responses recorded once, so the public demo costs
nothing per click, while the rest of the pipeline (intake, matching, verification,
approval, audit) runs for real on every replay. Uploads always go to the live model, even
when they are byte-for-byte a sample's files: the cache is consulted only inside
:func:`replay_scope`, which the run service opens for sample runs, and only for that
sample's own cassette.

A response is looked up by a hash of exactly what would be sent (schema name, system
prompt, user prompt). Prompts are deterministic (document fences use the document's own
hash), so a sample's requests hit the cache unless the code that builds prompts changed;
a test fails in that case, telling you to re-record (``scripts/record_demo_cache.py``).
Cached responses are still validated against the schema before use (rule 4).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog
from pydantic import BaseModel, Field

from tally_recon.errors import LLMUnavailable
from tally_recon.llm.base import LLMRequest, LLMResponse, StructuredLLM
from tally_recon.schemas.common import FrozenModel, LLMUsage

log = structlog.get_logger(__name__)


def model_name_of(llm: StructuredLLM) -> str:
    name = getattr(llm, "model_name", None)
    return name if isinstance(name, str) else type(llm).__name__


def request_key(request: LLMRequest[Any]) -> str:
    material = "\x00".join([request.schema.__name__, request.system, request.user])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class CassetteEntry(FrozenModel):
    key: str = Field(pattern=r"^[0-9a-f]{64}$")
    schema_name: str
    node: str
    model: str
    response: dict[str, Any]


class Cassette(FrozenModel):
    """One sample's recorded responses. ``recorded_with`` names the model, or
    ``offline-oracle`` when recorded without an API key (see the README)."""

    sample_id: str
    recorded_with: str
    entries: tuple[CassetteEntry, ...]


_replaying: ContextVar[str | None] = ContextVar("replay_sample", default=None)


@contextmanager
def replay_scope(sample_id: str | None) -> Iterator[None]:
    """Within this scope, model calls may be answered from ``sample_id``'s cassette.
    ``None`` (an upload) means: never replay."""
    token = _replaying.set(sample_id)
    try:
        yield
    finally:
        _replaying.reset(token)


@dataclass
class ResponseCache:
    entries: dict[str, dict[str, CassetteEntry]] = field(default_factory=dict)
    """sample_id -> request key -> recorded response."""
    recorded_with: dict[str, str] = field(default_factory=dict)
    """sample_id -> model it was recorded with."""

    @classmethod
    def load(cls, folder: Path) -> ResponseCache:
        cache = cls()
        for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
            cache.add(Cassette.model_validate_json(path.read_text(encoding="utf-8")))
        return cache

    def add(self, cassette: Cassette) -> None:
        self.recorded_with[cassette.sample_id] = cassette.recorded_with
        self.entries[cassette.sample_id] = {entry.key: entry for entry in cassette.entries}

    def get(self, sample_id: str, request: LLMRequest[Any]) -> CassetteEntry | None:
        return self.entries.get(sample_id, {}).get(request_key(request))


class ReplayLLM:
    """In a sample run, answers from that sample's cassette when it can. Everything else
    goes to ``live``, or fails cleanly with ``LLM_UNAVAILABLE`` when no live model is
    configured (LLM_PROVIDER=mock).

    ``hits``/``misses`` count lookups in sample runs only: a miss there means the
    cassette is stale or the reviewer chose differently from the recording."""

    def __init__(
        self,
        cache: ResponseCache,
        live: StructuredLLM | None,
        *,
        pacing_s: float = 0.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._cache = cache
        self._live = live
        self._pacing_s = pacing_s
        self._sleep = sleep
        self.hits = 0
        self.misses = 0

    @property
    def model_name(self) -> str:
        return model_name_of(self._live) if self._live is not None else "replay-only"

    @property
    def live(self) -> bool:
        return self._live is not None

    @property
    def recorded_with(self) -> dict[str, str]:
        """sample_id -> the model its cached responses came from."""
        return dict(self._cache.recorded_with)

    async def complete[T: BaseModel](self, request: LLMRequest[T]) -> LLMResponse[T]:
        sample_id = _replaying.get()
        entry = self._cache.get(sample_id, request) if sample_id is not None else None
        if entry is not None and entry.schema_name == request.schema.__name__:
            self.hits += 1
            if self._pacing_s:
                await self._sleep(self._pacing_s)
            parsed = request.schema.model_validate(entry.response)
            return LLMResponse(parsed=parsed, model=f"cached:{entry.model}"[:64], usage=LLMUsage())
        if sample_id is not None:
            self.misses += 1
        if self._live is None:
            raise LLMUnavailable("no cached response and no live model (LLM_PROVIDER=mock)")
        return await self._live.complete(request)


class RecordingLLM:
    """Wraps a model and keeps every successful response, for building a cassette."""

    def __init__(self, inner: StructuredLLM) -> None:
        self._inner = inner
        self.entries: dict[str, CassetteEntry] = {}

    @property
    def model_name(self) -> str:
        return model_name_of(self._inner)

    async def complete[T: BaseModel](self, request: LLMRequest[T]) -> LLMResponse[T]:
        response = await self._inner.complete(request)
        key = request_key(request)
        self.entries[key] = CassetteEntry(
            key=key,
            schema_name=request.schema.__name__,
            node=request.node,
            model=response.model,
            response=json.loads(response.parsed.model_dump_json()),
        )
        return response

    def cassette(self, sample_id: str, recorded_with: str) -> Cassette:
        ordered: Iterable[CassetteEntry] = sorted(self.entries.values(), key=lambda e: e.key)
        return Cassette(sample_id=sample_id, recorded_with=recorded_with, entries=tuple(ordered))
