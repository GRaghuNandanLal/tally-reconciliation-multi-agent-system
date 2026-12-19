from __future__ import annotations

import base64
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import httpx
from structlog.testing import capture_logs

from tally_recon.llm.budget import LLMCallRecord
from tally_recon.observability import LangfuseTracer, LogTracer, NodeSpan, create_tracer

T0 = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)
RUN = uuid4()


def span(status: str = "completed", error_code: str | None = None) -> NodeSpan:
    return NodeSpan(
        run_id=RUN, node="matching", started_at=T0, ended_at=T0 + timedelta(milliseconds=40),
        status=status, summary="3 lines matched", error_code=error_code,
    )  # fmt: skip


def call(run_id: object = RUN, outcome: str = "ok") -> LLMCallRecord:
    return LLMCallRecord(
        run_id=run_id, node="analyst", model="m", outcome=outcome, attempt=1,  # type: ignore[arg-type]
        input_tokens=10, output_tokens=5, cost_usd=Decimal("0.0001"), latency_ms=200, at=T0,
    )  # fmt: skip


class Collector:
    def __init__(self, status: int = 207) -> None:
        self.status = status
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(self.status, json={})

    def tracer(self) -> LangfuseTracer:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self))
        return LangfuseTracer(host="https://lf.example/", public_key="pk-lf-1",
                              secret_key="sk-lf-2", client=client)  # fmt: skip


async def test_log_tracer_logs_spans_with_duration() -> None:
    tracer = LogTracer()
    with capture_logs() as logs:
        await tracer.node(span())
        await tracer.llm_call(call())
        await tracer.flush()
        await tracer.aclose()
    assert logs == [
        {"event": "trace.node", "log_level": "info", "run_id": str(RUN), "node": "matching",
         "status": "completed", "duration_ms": 40, "error_code": None},
    ]  # fmt: skip


async def test_langfuse_batches_one_trace_with_spans_and_generations() -> None:
    collector = Collector()
    tracer = collector.tracer()
    await tracer.node(span())
    await tracer.llm_call(call(outcome="LLM_TIMEOUT"))
    await tracer.llm_call(call(run_id=None))  # calls outside a run are not traced
    await tracer.node(span("failed", "INTERNAL_ERROR"))
    await tracer.aclose()

    (request,) = collector.requests
    assert str(request.url) == "https://lf.example/api/public/ingestion"
    expected = base64.b64encode(b"pk-lf-1:sk-lf-2").decode()
    assert request.headers["authorization"] == f"Basic {expected}"
    batch = json.loads(request.content)["batch"]
    assert [e["type"] for e in batch] == [
        "trace-create", "span-create", "generation-create", "span-create",
    ]  # fmt: skip
    generation = batch[2]["body"]
    assert generation["traceId"] == str(RUN)
    assert generation["startTime"] == "2026-12-18T08:59:59.800000Z"
    assert generation["level"] == "ERROR" and generation["statusMessage"] == "LLM_TIMEOUT"
    assert batch[3]["body"]["level"] == "ERROR"


async def test_flush_with_nothing_buffered_sends_nothing() -> None:
    collector = Collector()
    await collector.tracer().flush()
    assert collector.requests == []


async def test_collector_outage_is_logged_and_dropped_never_raised() -> None:
    collector = Collector(status=503)
    tracer = collector.tracer()
    await tracer.node(span())
    with capture_logs() as logs:
        await tracer.flush()
    assert logs[0]["event"] == "trace.export_failed" and logs[0]["events"] == 2
    await tracer.flush()
    assert len(collector.requests) == 1  # the failed batch is not retried forever


async def test_buffer_is_bounded_while_the_collector_is_down() -> None:
    tracer = Collector().tracer()
    for _ in range(LangfuseTracer.MAX_BUFFER + 50):
        await tracer.llm_call(call())
    assert len(tracer._buffer) == LangfuseTracer.MAX_BUFFER


def test_create_tracer_needs_both_keys() -> None:
    assert isinstance(create_tracer(host=None, public_key="pk", secret_key=None), LogTracer)
    tracer = create_tracer(host=None, public_key="pk", secret_key="sk")
    assert isinstance(tracer, LangfuseTracer)
    assert tracer._url == "https://cloud.langfuse.com/api/public/ingestion"
