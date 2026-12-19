"""Oversized bodies are refused before they are read, with the standard error shape."""

from __future__ import annotations

import json
from typing import Any

from tally_recon.api.limits import DEFAULT_MAX_BODY_BYTES, upload_body_limit
from tests.http_support import Api, SettingsFactory, assert_error_shape, serve

CHUNK = 64 * 1024


class Wire:
    """A raw ASGI exchange, to observe exactly how much of the body the app pulled."""

    def __init__(self, chunks: int) -> None:
        self.chunks_left = chunks
        self.reads = 0
        self.sent: list[dict[str, Any]] = []

    async def receive(self) -> dict[str, Any]:
        self.reads += 1
        self.chunks_left -= 1
        return {"type": "http.request", "body": b"0" * CHUNK, "more_body": self.chunks_left > 0}

    async def send(self, message: dict[str, Any]) -> None:
        self.sent.append(message)

    @property
    def status(self) -> int:
        return int(next(m for m in self.sent if m["type"] == "http.response.start")["status"])

    @property
    def headers(self) -> dict[str, str]:
        start = next(m for m in self.sent if m["type"] == "http.response.start")
        return {k.decode(): v.decode() for k, v in start["headers"]}

    @property
    def body(self) -> dict[str, Any]:
        raw = b"".join(m.get("body", b"") for m in self.sent if m["type"] == "http.response.body")
        parsed: dict[str, Any] = json.loads(raw)
        return parsed


def http_scope(path: str, headers: list[tuple[bytes, bytes]]) -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"localhost:8000"), *headers],
        "client": ("203.0.113.7", 50000),
        "server": ("localhost", 8000),
    }


async def test_declared_length_over_the_limit_is_refused_without_reading(api: Api) -> None:
    limit = upload_body_limit(api.runtime.settings)
    wire = Wire(chunks=1000)
    headers = [
        (b"content-type", b"multipart/form-data; boundary=x"),
        (b"content-length", str(limit + 1).encode()),
    ]
    await api.app(http_scope("/api/runs", headers), wire.receive, wire.send)
    assert wire.reads == 0
    assert wire.status == 413
    assert wire.body["error_code"] == "DOC_TOO_LARGE"
    assert wire.body["request_id"] == wire.headers["x-request-id"]
    assert "content-security-policy" in wire.headers


async def test_chunked_body_is_cut_off_at_the_first_chunk_past_the_limit(api: Api) -> None:
    limit = upload_body_limit(api.runtime.settings)
    wire = Wire(chunks=1000)  # ~64 MB if read to the end; no Content-Length
    headers = [(b"content-type", b"multipart/form-data; boundary=x")]
    await api.app(http_scope("/api/runs", headers), wire.receive, wire.send)
    assert wire.status == 413
    assert wire.body["error_code"] == "DOC_TOO_LARGE"
    assert wire.reads == limit // CHUNK + 1


async def test_other_routes_take_only_small_bodies(api: Api) -> None:
    run = await api.sample_to_review()
    url = f"/api/runs/{run['run_id']}/decisions/{run['review_items'][0]['discrepancy']['id']}"
    padded = json.dumps({"choice": "approve", "pad": "x" * DEFAULT_MAX_BODY_BYTES})
    response = await api.client.put(
        url, content=padded, headers={"content-type": "application/json"}
    )
    assert_error_shape(response, 413, "DOC_TOO_LARGE")


async def test_a_too_large_body_on_an_unknown_route_still_gets_the_standard_shape(
    api: Api,
) -> None:
    response = await api.client.post(
        "/api/nothing-here", content=b"x" * (DEFAULT_MAX_BODY_BYTES + 1)
    )
    assert_error_shape(response, 413, "DOC_TOO_LARGE")


async def test_upload_limit_follows_max_upload_bytes(make_settings: SettingsFactory) -> None:
    async with serve(make_settings(max_upload_bytes=2_000)) as api:
        limit = upload_body_limit(api.runtime.settings)
        big = {"invoice": ("invoice.pdf", b"%PDF-" + b"0" * limit, "application/pdf")}
        response = await api.client.post("/api/runs", files=big)
    body = assert_error_shape(response, 413, "DOC_TOO_LARGE")
    assert body["message"] == "The upload is larger than the allowed size."


async def test_a_malformed_content_length_does_not_crash_the_limiter(api: Api) -> None:
    wire = Wire(chunks=1)
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", "\u00b2".encode("latin-1")),
    ]
    await api.app(http_scope("/api/runs/samples/01_clean_match", headers), wire.receive, wire.send)
    assert wire.status != 500
