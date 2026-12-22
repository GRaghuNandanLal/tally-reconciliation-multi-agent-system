"""Health checks, the page, headers, CORS and the metadata endpoints."""

from __future__ import annotations

import re

import pytest

from tally_recon.api import routes
from tally_recon.api.routes import REVIEWER_COOKIE, WEB_DIR
from tests.http_support import BASE_URL, Api, SettingsFactory, assert_error_shape, serve


async def test_healthz_answers_get_and_head(api: Api) -> None:
    assert (await api.client.get("/healthz")).json() == {"status": "ok", "commit": "unknown"}
    assert (await api.client.head("/healthz")).status_code == 200


async def test_readyz_checks_database_and_schema(api: Api) -> None:
    response = await api.client.get("/readyz")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {"database": "ok", "schema": "ok"}}


async def test_readyz_is_503_when_schema_is_behind(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def old_revision(_engine: object) -> str:
        return "0001"

    monkeypatch.setattr(routes, "schema_revision", old_revision)
    response = await api.client.get("/readyz")
    assert response.status_code == 503
    assert response.json()["checks"] == {"database": "ok", "schema": "not at head"}


async def test_readyz_is_503_without_detail_when_database_fails(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(_engine: object) -> str:
        raise OSError("connection refused to db.internal:5432 as admin")

    monkeypatch.setattr(routes, "schema_revision", broken)
    response = await api.client.get("/readyz")
    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "checks": {"database": "unreachable", "schema": "unknown"},
    }
    assert "db.internal" not in response.text


async def test_page_sets_anonymous_reviewer_cookie(api: Api) -> None:
    response = await api.client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    cookie = response.headers["set-cookie"]
    assert re.match(rf"{REVIEWER_COOKIE}=anon-[0-9a-f]{{10}};", cookie)
    assert "HttpOnly" in cookie
    assert "SameSite=strict" in cookie
    assert "Secure" not in cookie  # plain http locally
    again = await api.client.get("/")
    assert "set-cookie" not in again.headers  # the client sent it back: kept


async def test_every_response_carries_security_headers(api: Api) -> None:
    for path in ("/", "/api/config", "/static/app.js", "/does-not-exist"):
        headers = (await api.client.get(path)).headers
        csp = headers["content-security-policy"]
        assert "script-src 'self'" in csp
        assert "'unsafe-inline'" not in csp
        assert "frame-ancestors 'none'" in csp
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["x-frame-options"] == "DENY"
        assert headers["referrer-policy"] == "no-referrer"
        assert "strict-transport-security" not in headers


async def test_https_deployments_add_hsts_and_secure_cookies(
    make_settings: SettingsFactory,
) -> None:
    async with serve(make_settings(public_base_url="https://recon.example.com")) as api:
        response = await api.client.get("/")
    assert response.headers["strict-transport-security"].startswith("max-age=")
    assert "Secure" in response.headers["set-cookie"]


async def test_api_responses_are_not_cached(api: Api) -> None:
    assert (await api.client.get("/api/config")).headers["cache-control"] == "no-store"


async def test_request_id_is_echoed_when_well_formed_and_replaced_otherwise(api: Api) -> None:
    echoed = await api.client.get("/healthz", headers={"X-Request-ID": "req-0123456789"})
    assert echoed.headers["x-request-id"] == "req-0123456789"
    for bad in ("short", "x" * 65, "<script>alert(1)</script>"):
        replaced = await api.client.get("/healthz", headers={"X-Request-ID": bad})
        assert re.fullmatch(r"[0-9a-f]{32}", replaced.headers["x-request-id"])


async def test_cors_allows_only_the_apps_own_origin(api: Api) -> None:
    preflight = {"Access-Control-Request-Method": "POST"}
    own = await api.client.options("/api/runs", headers={"Origin": BASE_URL, **preflight})
    assert own.headers["access-control-allow-origin"] == BASE_URL
    other = await api.client.options(
        "/api/runs", headers={"Origin": "https://evil.example", **preflight}
    )
    assert "access-control-allow-origin" not in other.headers
    simple = await api.client.get("/api/config", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in simple.headers


async def test_openapi_schema_is_served_but_cdn_docs_are_off(api: Api) -> None:
    schema = (await api.client.get("/api/openapi.json")).json()
    assert "/api/runs/{run_id}/decisions/{discrepancy_id}" in schema["paths"]
    assert_error_shape(await api.client.get("/docs"), 404, "NOT_FOUND")


async def test_config_reports_mock_mode_and_limits(api: Api) -> None:
    body = (await api.client.get("/api/config")).json()
    assert body == {
        "demo_mode": True,
        "live_llm": False,
        "max_upload_bytes": api.runtime.settings.max_upload_bytes,
        "max_pages": api.runtime.settings.max_pages,
        "max_ocr_pages": api.runtime.settings.max_ocr_pages,
        "rate_limit_runs_per_minute": 50,
    }


async def test_samples_disclose_how_their_responses_were_recorded(api: Api) -> None:
    samples = (await api.client.get("/api/samples")).json()
    assert len(samples) == 8
    assert {s["responses_recorded_with"] for s in samples} == {"offline-oracle"}
    assert samples[0]["id"] == "01_clean_match"
    assert "uploads" not in samples[0]  # metadata only, never file bytes


# --------------------------------------------------------------------------- #
# The static UI: the CSP forbids inline code; model and document text is untrusted
# --------------------------------------------------------------------------- #
def test_page_has_no_inline_script_or_style() -> None:
    html = (WEB_DIR / "index.html").read_text()
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html), "inline <script>"
    assert "<style" not in html
    assert not re.search(r"\sstyle=", html)
    assert not re.search(r"\son[a-z]+=", html), "inline event handler"


def test_ui_script_never_parses_html_from_strings() -> None:
    script = (WEB_DIR / "app.js").read_text()
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert sink not in script, f"{sink} would let document text run as markup"


async def test_static_assets_are_served(api: Api) -> None:
    for name, kind in (("app.js", "javascript"), ("styles.css", "text/css")):
        response = await api.client.get(f"/static/{name}")
        assert response.status_code == 200
        assert kind in response.headers["content-type"]
