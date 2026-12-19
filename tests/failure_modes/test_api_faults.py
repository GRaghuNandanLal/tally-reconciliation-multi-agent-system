"""HTTP-layer failures: unknown routes, wrong methods, rate limits, unhandled exceptions.

Each answers with the one error shape and leaks nothing internal.
"""

from __future__ import annotations

import pytest

from tally_recon.api.ratelimit import RateLimiter
from tally_recon.errors import ErrorCode, RateLimitExceededError
from tests.http_support import Api, SettingsFactory, assert_error_shape, serve


@pytest.mark.covers(ErrorCode.NOT_FOUND)
async def test_unknown_route_is_a_json_404(api: Api) -> None:
    body = assert_error_shape(await api.client.get("/wp-admin/../etc/passwd"), 404, "NOT_FOUND")
    assert body["message"] == "Not found."
    assert "passwd" not in body["message"]
    assert_error_shape(await api.client.get("/static/missing.js"), 404, "NOT_FOUND")


@pytest.mark.covers(ErrorCode.METHOD_NOT_ALLOWED)
async def test_wrong_method_is_a_json_405_with_allow(api: Api) -> None:
    response = await api.client.delete("/api/config")
    assert_error_shape(response, 405, "METHOD_NOT_ALLOWED")
    assert response.headers["allow"] == "GET"


@pytest.mark.covers(ErrorCode.RATE_LIMITED)
async def test_run_creation_is_rate_limited_per_client(make_settings: SettingsFactory) -> None:
    settings = make_settings(rate_limit_runs_per_minute=2)
    async with serve(settings) as api:
        for _ in range(2):
            assert (await api.client.post("/api/runs/samples/01_clean_match")).status_code == 202
        limited = await api.client.post("/api/runs/samples/01_clean_match")
        body = assert_error_shape(limited, 429, "RATE_LIMITED")
        assert 1 <= int(limited.headers["retry-after"]) <= 60
        assert body["message"] == "Too many requests. Please wait a minute and try again."

        reads = [await api.client.get("/api/samples") for _ in range(5)]
        assert {r.status_code for r in reads} == {200}  # only run creation is limited

    async with serve(settings, client_ip="198.51.100.9") as other:
        # a fresh process here, but the point stands: the key is the client address
        assert (await other.client.post("/api/runs/samples/01_clean_match")).status_code == 202


@pytest.mark.covers(ErrorCode.RATE_LIMITED)
def test_rate_limit_window_slides_and_isolates_clients() -> None:
    now = [0.0]
    limiter = RateLimiter(2, window_s=60, clock=lambda: now[0])
    limiter.hit("a")
    now[0] = 30
    limiter.hit("a")
    limiter.hit("b")  # its own budget
    with pytest.raises(RateLimitExceededError) as raised:
        limiter.hit("a")
    assert raised.value.retry_after_s == pytest.approx(30)
    now[0] = 60.0  # the first hit has left the window
    limiter.hit("a")


def test_rate_limiter_memory_is_bounded() -> None:
    limiter = RateLimiter(1, max_clients=3, clock=lambda: 0.0)
    for client in "abcd":
        limiter.hit(client)
    limiter.hit("a")  # evicted as least recently used, so it starts over


@pytest.mark.covers(ErrorCode.INTERNAL_ERROR)
async def test_unhandled_exception_is_a_generic_500(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("SELECT * FROM runs -- /srv/app/secret.py sk-live-abc123")

    monkeypatch.setattr(api.runtime.store, "list_audit", explode)
    run = await api.sample_to_review()
    response = await api.client.get(f"/api/runs/{run['run_id']}/audit")
    body = assert_error_shape(response, 500, "INTERNAL_ERROR")
    for secret in ("SELECT", "secret.py", "sk-live", "RuntimeError"):
        assert secret not in response.text
    assert body["details"] == []
    assert "content-security-policy" in response.headers
