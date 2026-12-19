"""The post-deploy smoke test passes against the real app, and each check can fail."""

from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest

import smoke_test
from smoke_test import CHECKS, run_checks, wait_for_commit
from tests.http_support import Api


async def test_every_check_passes_against_the_real_app(api: Api) -> None:
    results = await run_checks(api.client)
    assert [(r.name, r.ok, r.detail) for r in results] == [(name, True, "") for name, _ in CHECKS]


def fake(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="https://tally.example.com"
    )


def broken_everywhere(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/healthz":
        return httpx.Response(200, json={"status": "ok", "commit": "abc1234"})
    if request.url.path == "/readyz":
        return httpx.Response(503, json={"status": "not ready"})
    if request.url.path == "/":
        return httpx.Response(200, text="<html>", headers={"content-type": "text/html"})
    if request.url.path == "/api/config":
        return httpx.Response(200, json={"demo_mode": True})
    if request.url.path == "/api/samples":
        return httpx.Response(200, json=[{"id": "01_clean_match"}])
    if request.method == "OPTIONS":
        return httpx.Response(200, headers={"access-control-allow-origin": "*"})
    if request.url.path.startswith("/api/runs/samples/"):
        return httpx.Response(429, json={"error_code": "RATE_LIMITED"})
    return httpx.Response(500, text="Traceback (most recent call last): /app/x.py")


async def test_each_check_reports_its_own_failure() -> None:
    async with fake(broken_everywhere) as client:
        results = {r.name: r for r in await run_checks(client)}
    assert not any(r.ok for r in results.values())
    assert "readyz 503" in results["health and readiness"].detail
    assert "CSP" in results["page and security headers"].detail
    assert "not JSON" in results["JSON API and error shape"].detail
    assert "foreign origin allowed" in results["CORS locked to own origin"].detail
    assert "429" in results["sample run 01_clean_match over SSE"].detail


async def test_https_deployments_must_send_hsts_and_secure_cookies(api: Api) -> None:
    async def via_app(request: httpx.Request) -> httpx.Response:
        real = await api.client.request(request.method, request.url.path)
        return httpx.Response(real.status_code, headers=real.headers, content=real.content)

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(via_app), base_url="https://tally.example.com"
    )
    async with client:
        results = {r.name: r for r in await run_checks(client)}
    page = results["page and security headers"]
    assert not page.ok and "Secure" in page.detail  # the app was told it is plain http


async def test_waits_for_the_new_commit() -> None:
    answers = iter(["old1234", "old1234", "new5678"])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ok", "commit": next(answers)})

    async with fake(handler) as client:
        assert await wait_for_commit(client, "new5678", timeout_s=5, interval_s=0)


async def test_gives_up_when_the_commit_never_appears() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/healthz":
            raise httpx.ConnectError("spinning up")
        return httpx.Response(404)

    async with fake(handler) as client:
        assert not await wait_for_commit(client, "new5678", timeout_s=0, interval_s=0)


def test_cli_refuses_plain_http_to_remote_hosts(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        smoke_test.main(["http://tally.example.com"])
    assert exit_info.value.code == 2
    assert "must be https" in capsys.readouterr().err


def test_cli_exit_code_when_the_commit_never_appears(monkeypatch: pytest.MonkeyPatch) -> None:
    async def never(*_args: object, **_kwargs: object) -> bool:
        return False

    monkeypatch.setattr(smoke_test, "wait_for_commit", never)
    assert smoke_test.main(["https://tally.example.com", "--expect-commit", "abc1234"]) == 2
