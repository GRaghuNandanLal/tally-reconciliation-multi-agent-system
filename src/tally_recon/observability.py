"""Tracing: Langfuse when keys are configured, JSON log lines otherwise.

A run is one trace; each graph node is a span; each provider call is a generation with
model, token usage, latency, cost and outcome code. Traces carry **metadata only**: no
prompts, document text or model output, the same policy as the logs.

Langfuse is reached through its public ingestion HTTP API (batched, basic auth) rather
than the SDK, which keeps the dependency surface small. Tracing must never affect a run:
export failures are logged and dropped.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol
from uuid import UUID, uuid4

import httpx
import structlog

from tally_recon.llm.budget import LLMCallRecord

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class NodeSpan:
    run_id: UUID
    node: str
    started_at: datetime
    ended_at: datetime
    status: str
    """``completed``, ``completed_with_errors`` or ``failed``."""
    summary: str
    error_code: str | None = None


class Tracer(Protocol):
    async def node(self, span: NodeSpan) -> None: ...

    async def llm_call(self, call: LLMCallRecord) -> None: ...

    async def flush(self) -> None: ...

    async def aclose(self) -> None: ...


class LogTracer:
    """Default: spans become JSON log lines (LLM calls are already logged by the client)."""

    async def node(self, span: NodeSpan) -> None:
        log.info(
            "trace.node",
            run_id=str(span.run_id),
            node=span.node,
            status=span.status,
            duration_ms=round((span.ended_at - span.started_at).total_seconds() * 1000),
            error_code=span.error_code,
        )

    async def llm_call(self, call: LLMCallRecord) -> None:
        return None

    async def flush(self) -> None:
        return None

    async def aclose(self) -> None:
        return None


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


class LangfuseTracer:
    MAX_BUFFER = 1000

    def __init__(
        self,
        *,
        host: str,
        public_key: str,
        secret_key: str,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._url = host.rstrip("/") + "/api/public/ingestion"
        self._client = client or httpx.AsyncClient(timeout=5.0)
        self._auth = httpx.BasicAuth(public_key, secret_key)
        self._buffer: list[dict[str, Any]] = []
        self._traces: set[UUID] = set()
        self._lock = asyncio.Lock()

    def _event(self, type_: str, body: dict[str, Any]) -> None:
        if len(self._buffer) >= self.MAX_BUFFER:
            self._buffer.pop(0)  # bounded memory if the collector is down
        self._buffer.append(
            {"id": str(uuid4()), "timestamp": _iso(datetime.now(UTC)), "type": type_, "body": body}
        )

    def _ensure_trace(self, run_id: UUID, at: datetime) -> None:
        if run_id not in self._traces:
            self._traces.add(run_id)
            self._event(
                "trace-create",
                {"id": str(run_id), "name": "reconciliation-run", "timestamp": _iso(at)},
            )

    async def node(self, span: NodeSpan) -> None:
        self._ensure_trace(span.run_id, span.started_at)
        self._event(
            "span-create",
            {
                "id": str(uuid4()),
                "traceId": str(span.run_id),
                "name": span.node,
                "startTime": _iso(span.started_at),
                "endTime": _iso(span.ended_at),
                "level": "ERROR" if span.status == "failed" else "DEFAULT",
                "statusMessage": span.error_code,
                "metadata": {"status": span.status, "summary": span.summary},
            },
        )

    async def llm_call(self, call: LLMCallRecord) -> None:
        if call.run_id is None:
            return
        self._ensure_trace(call.run_id, call.at)
        self._event(
            "generation-create",
            {
                "id": str(uuid4()),
                "traceId": str(call.run_id),
                "name": f"{call.node}.llm",
                "model": call.model,
                "startTime": _iso(call.at - timedelta(milliseconds=call.latency_ms)),
                "endTime": _iso(call.at),
                "usage": {
                    "input": call.input_tokens,
                    "output": call.output_tokens,
                    "unit": "TOKENS",
                },
                "level": "DEFAULT" if call.outcome == "ok" else "ERROR",
                "statusMessage": None if call.outcome == "ok" else call.outcome,
                "metadata": {"attempt": call.attempt, "cost_usd": str(call.cost_usd)},
            },
        )

    async def flush(self) -> None:
        async with self._lock:
            if not self._buffer:
                return
            batch, self._buffer = self._buffer, []
            try:
                response = await self._client.post(
                    self._url, json={"batch": batch}, auth=self._auth
                )
                response.raise_for_status()
            except httpx.HTTPError as exc:
                log.warning("trace.export_failed", events=len(batch), error=type(exc).__name__)

    async def aclose(self) -> None:
        await self.flush()
        await self._client.aclose()


def create_tracer(
    *, host: str | None, public_key: str | None, secret_key: str | None
) -> LogTracer | LangfuseTracer:
    if public_key and secret_key:
        return LangfuseTracer(
            host=host or "https://cloud.langfuse.com", public_key=public_key, secret_key=secret_key
        )
    return LogTracer()
