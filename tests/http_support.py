"""Drive the real ASGI app (lifespan included) in-process over httpx.

The ``make_settings`` and ``api`` fixtures are registered in ``tests/conftest.py``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx

from tally_recon.api.app import create_app
from tally_recon.config import Settings, load_settings
from tally_recon.runtime import Runtime
from tally_recon.schemas.run import RunEventType

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://localhost:8000"
CLIENT_IP = "203.0.113.7"
SettingsFactory = Callable[..., Settings]


def settings_factory(db_url: str) -> SettingsFactory:
    """Mock-LLM settings on a migrated SQLite copy; keyword arguments override."""

    def make(**overrides: Any) -> Settings:
        values: dict[str, Any] = {
            "_env_file": None,
            "app_env": "local",
            "llm_provider": "mock",
            "database_url": db_url,
            "demo_dir": ROOT / "data" / "demo",
            "demo_cache_dir": ROOT / "data" / "demo_cache",
            "replay_pacing_s": 0,
            "shutdown_grace_s": 2,
            "db_connect_retries": 1,
            "db_connect_backoff_s": 0.01,
            "rate_limit_runs_per_minute": 50,
        }
        values.update(overrides)
        return load_settings(**values)

    return make


class Api:
    """An in-process client plus the app's runtime, for assertions on server state."""

    def __init__(self, client: httpx.AsyncClient, runtime: Runtime, app: Any) -> None:
        self.client = client
        self.runtime = runtime
        self.app = app

    async def wait_for(self, run_id: str, *statuses: str, timeout_s: float = 20) -> dict[str, Any]:
        async with asyncio.timeout(timeout_s):
            while True:
                response = await self.client.get(f"/api/runs/{run_id}")
                assert response.status_code == 200, response.text
                body: dict[str, Any] = response.json()
                if body["status"] in statuses:
                    return body
                await asyncio.sleep(0.05)

    async def sample_to_review(self, sample_id: str = "08_multiple_issues") -> dict[str, Any]:
        created = await self.client.post(f"/api/runs/samples/{sample_id}")
        assert created.status_code == 202, created.text
        run = await self.wait_for(created.json()["run_id"], "awaiting_approval")
        # The status is committed just before its event. Wait for the event too, so a test
        # never sees it arrive late.
        async with asyncio.timeout(20):
            while True:
                events = await self.runtime.store.list_events(UUID(run["run_id"]))
                if any(e.type is RunEventType.AWAITING_APPROVAL for e in events):
                    return run
                await asyncio.sleep(0.01)

    async def decide_all(self, run: dict[str, Any], **body: Any) -> None:
        for item in run["review_items"]:
            response = await self.client.put(
                f"/api/runs/{run['run_id']}/decisions/{item['discrepancy']['id']}",
                json=body or {"choice": "approve"},
            )
            assert response.status_code == 200, response.text


@asynccontextmanager
async def serve(
    settings: Settings, *, client_ip: str = CLIENT_IP, **app_kwargs: Any
) -> AsyncIterator[Api]:
    app = create_app(settings, **app_kwargs)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, client=(client_ip, 50_000))
        async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as client:
            yield Api(client, app.state.runtime, app)


def assert_error_shape(response: httpx.Response, status: int, code: str) -> dict[str, Any]:
    """The one error shape, with the request id that the header carries too."""
    assert response.status_code == status, response.text
    body: dict[str, Any] = response.json()
    assert set(body) == {"error_code", "message", "request_id", "details"}
    assert body["error_code"] == code
    assert body["request_id"] == response.headers["x-request-id"]
    assert "Traceback" not in response.text
    return body
