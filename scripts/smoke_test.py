"""Smoke-test a running deployment from the outside, the way a visitor would reach it.

    uv run python scripts/smoke_test.py https://tally-recon.onrender.com
    uv run python scripts/smoke_test.py "$URL" --expect-commit "$GITHUB_SHA" --wait 900

With ``--expect-commit`` it first waits until ``/healthz`` reports that commit, so it
tests the version just deployed rather than the one being replaced. Then it checks
health and readiness, the page and its security headers, the JSON API and its error
shape, CORS, and one complete sample run streamed over SSE. The sample replays recorded
responses, so the test never spends model budget; it uses one of the visitor rate limit's
runs. It sends no secrets and prints no response bodies beyond short excerpts.

Exit status: 0 all checks passed, 1 a check failed, 2 the expected commit never appeared.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx

SAMPLE = "01_clean_match"  # completes without a reviewer, so the run reaches its end
SAMPLE_TIMEOUT_S = 120.0
FOREIGN_ORIGIN = "https://smoke-test.invalid"


class CheckFailed(Exception):
    pass


@dataclass(frozen=True)
class Result:
    name: str
    ok: bool
    detail: str = ""


def expect(condition: bool, detail: str) -> None:
    if not condition:
        raise CheckFailed(detail)


def body(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        raise CheckFailed(
            f"{response.request.url.path}: not JSON ({response.status_code})"
        ) from None


async def wait_for_commit(
    client: httpx.AsyncClient, commit: str, *, timeout_s: float, interval_s: float = 10.0
) -> bool:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            response = await client.get("/healthz")
            if response.status_code == 200 and body(response).get("commit") == commit:
                return True
        except (httpx.HTTPError, CheckFailed):
            pass  # restarting or spinning up: keep waiting
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(interval_s)


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
async def check_health(client: httpx.AsyncClient) -> None:
    live = await client.get("/healthz")
    expect(live.status_code == 200 and body(live)["status"] == "ok", f"healthz {live.status_code}")
    ready = await client.get("/readyz")
    expect(ready.status_code == 200, f"readyz {ready.status_code}: {ready.text[:120]}")
    expect(body(ready)["checks"] == {"database": "ok", "schema": "ok"}, "readyz checks")


async def check_page(client: httpx.AsyncClient) -> None:
    page = await client.get("/")
    expect(page.status_code == 200, f"page {page.status_code}")
    expect(page.headers.get("content-type", "").startswith("text/html"), "page is not HTML")
    csp = page.headers.get("content-security-policy", "")
    expect("default-src 'self'" in csp and "unsafe-inline" not in csp, f"CSP: {csp[:80]!r}")
    expect(page.headers.get("x-content-type-options") == "nosniff", "nosniff missing")
    expect(page.headers.get("x-frame-options") == "DENY", "X-Frame-Options missing")
    cookie = page.headers.get("set-cookie", "")
    expect("tr_reviewer=anon-" in cookie and "HttpOnly" in cookie, "reviewer cookie missing")
    if str(client.base_url).startswith("https://"):
        expect("Secure" in cookie, "cookie not Secure over https")
        expect("strict-transport-security" in page.headers, "HSTS missing over https")
    for asset in ("/static/app.js", "/static/styles.css"):
        expect((await client.get(asset)).status_code == 200, f"{asset} not served")


async def check_api(client: httpx.AsyncClient) -> None:
    config = body(await client.get("/api/config"))
    expect(config["demo_mode"] is True, "demo mode is off on the public demo")
    samples = body(await client.get("/api/samples"))
    expect(any(s["id"] == SAMPLE for s in samples), f"sample {SAMPLE} not offered")
    missing = await client.get("/api/runs/00000000-0000-4000-8000-000000000000")
    shape = body(missing)
    expect(missing.status_code == 404, f"unknown run gave {missing.status_code}")
    expect(set(shape) >= {"error_code", "message", "request_id"}, f"error shape: {sorted(shape)}")
    expect("Traceback" not in missing.text and "/app/" not in missing.text, "internals leaked")
    expect(missing.headers.get("cache-control") == "no-store", "API response is cacheable")


async def check_cors(client: httpx.AsyncClient) -> None:
    preflight = await client.options(
        "/api/runs",
        headers={"Origin": FOREIGN_ORIGIN, "Access-Control-Request-Method": "POST"},
    )
    allowed = preflight.headers.get("access-control-allow-origin")
    expect(allowed is None, f"foreign origin allowed: {allowed!r}")


async def check_sample_run(client: httpx.AsyncClient) -> None:
    created = await client.post(f"/api/runs/samples/{SAMPLE}")
    expect(created.status_code == 202, f"start sample: {created.status_code} {created.text[:120]}")
    run_id = body(created)["run_id"]
    seen: list[str] = []
    async with asyncio.timeout(SAMPLE_TIMEOUT_S):
        async with client.stream("GET", f"/api/runs/{run_id}/events") as stream:
            expect(stream.status_code == 200, f"events {stream.status_code}")
            expect(
                stream.headers.get("content-type", "").startswith("text/event-stream"),
                "events are not an event stream",
            )
            async for line in stream.aiter_lines():
                if line.startswith("event:"):
                    seen.append(line.removeprefix("event:").strip())
    expect(seen[:1] == ["run_started"], f"stream began with {seen[:1]}")
    expect(seen[-1:] == ["run_completed"], f"stream ended with {seen[-1:]} after {len(seen)}")
    run = body(await client.get(f"/api/runs/{run_id}"))
    expect(run["status"] == "completed", f"run ended {run['status']}")
    expect(run["usage"]["calls"] == 0, "a sample run called the model")  # replayed
    audit = body(await client.get(f"/api/runs/{run_id}/audit"))
    expect(audit["chain_intact"] is True and len(audit["records"]) > 3, "audit chain")


CHECKS: tuple[tuple[str, Callable[[httpx.AsyncClient], Awaitable[None]]], ...] = (
    ("health and readiness", check_health),
    ("page and security headers", check_page),
    ("JSON API and error shape", check_api),
    ("CORS locked to own origin", check_cors),
    (f"sample run {SAMPLE} over SSE", check_sample_run),
)


async def run_checks(client: httpx.AsyncClient) -> list[Result]:
    results: list[Result] = []
    for name, check in CHECKS:
        try:
            await check(client)
        except CheckFailed as exc:
            results.append(Result(name, False, str(exc)))
        except (httpx.HTTPError, TimeoutError, KeyError, TypeError) as exc:
            results.append(Result(name, False, f"{type(exc).__name__}: {str(exc)[:120]}"))
        else:
            results.append(Result(name, True))
    return results


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
async def smoke(args: argparse.Namespace) -> int:
    headers = {"User-Agent": "tally-recon-smoke-test"}
    async with httpx.AsyncClient(
        base_url=args.base_url, timeout=30.0, headers=headers, follow_redirects=False
    ) as client:
        if args.expect_commit:
            print(f"waiting up to {args.wait:.0f}s for commit {args.expect_commit[:12]} ...")
            if not await wait_for_commit(client, args.expect_commit, timeout_s=args.wait):
                print(f"FAIL the deployment never reported commit {args.expect_commit[:12]}")
                return 2
        results = await run_checks(client)
    for r in results:
        print(f"{'PASS' if r.ok else 'FAIL'} {r.name}" + (f": {r.detail}" if r.detail else ""))
    failed = sum(not r.ok for r in results)
    print(json.dumps({"checks": len(results), "failed": failed}))
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("base_url", help="e.g. https://tally-recon.onrender.com")
    parser.add_argument("--expect-commit", default=None, help="wait for this /healthz commit")
    parser.add_argument("--wait", type=float, default=900.0, help="seconds to wait for it")
    args = parser.parse_args(argv)
    if not args.base_url.startswith(("https://", "http://localhost", "http://127.0.0.1")):
        parser.error("base_url must be https (plain http only for localhost)")
    return asyncio.run(smoke(args))


if __name__ == "__main__":
    sys.exit(main())
