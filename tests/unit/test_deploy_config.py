"""The deployment files agree with the app: what render.yaml sets is what Settings accepts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from tally_recon.config import AppEnv, LLMProvider, Settings, load_settings

ROOT = Path(__file__).resolve().parents[2]

# What Render injects at run time, and placeholders for the `sync: false` values that are
# typed into the Dashboard (never in git).
RENDER_RUNTIME = {
    "RENDER_EXTERNAL_URL": "https://tally-recon.onrender.com",
    "RENDER_GIT_COMMIT": "0123456789abcdef0123456789abcdef01234567",
}
DASHBOARD_VALUES = {
    "OPENAI_API_KEY": "sk-placeholder",
    "OPENAI_BASE_URL": "https://api.groq.com/openai/v1",
    "OPENAI_MODEL": "placeholder-model",
    "LLM_INPUT_PRICE_PER_MTOK_USD": "1.00",
    "LLM_OUTPUT_PRICE_PER_MTOK_USD": "4.00",
}
INTERNAL_DATABASE_URL = "postgresql://tally_recon:pw@dpg-internal-a/tally_recon"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def blueprint() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load((ROOT / "render.yaml").read_text())
    return loaded


def web_env() -> list[dict[str, Any]]:
    (web,) = [s for s in blueprint()["services"] if s["type"] == "web"]
    env: list[dict[str, Any]] = web["envVars"]
    return env


def test_render_env_vars_produce_valid_production_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in web_env():
        if "value" in var:
            value = str(var["value"])
        elif var.get("sync") is False:
            value = DASHBOARD_VALUES[var["key"]]
        else:
            assert var["fromDatabase"]["property"] == "connectionString"
            value = INTERNAL_DATABASE_URL
        monkeypatch.setenv(var["key"], value)
    for key, value in RENDER_RUNTIME.items():
        monkeypatch.setenv(key, value)

    settings = load_settings(_env_file=None)

    assert settings.app_env is AppEnv.PRODUCTION
    assert settings.llm_provider is LLMProvider.OPENAI
    assert settings.demo_mode is True
    assert settings.public_base_url == "https://tally-recon.onrender.com"
    assert settings.database_url.get_secret_value().startswith("postgresql+psycopg://")
    assert settings.render_git_commit == RENDER_RUNTIME["RENDER_GIT_COMMIT"]


def test_every_render_env_var_is_a_real_setting() -> None:
    known = {name.upper() for name in Settings.model_fields}
    assert [v["key"] for v in web_env() if v["key"] not in known] == []


def test_secrets_are_never_given_values_in_the_blueprint() -> None:
    for var in web_env():
        if var["key"] in DASHBOARD_VALUES:
            assert var == {"key": var["key"], "sync": False}


RENDER_DEFAULT_SHUTDOWN_DELAY_S = 30  # Render's default; the free plan cannot change it


def test_render_shutdown_window_outlasts_the_apps_grace_period() -> None:
    """uvicorn waits SHUTDOWN_GRACE_S + 5 (see __main__); Render must not SIGKILL sooner."""
    (web,) = [s for s in blueprint()["services"] if s["type"] == "web"]
    grace = next(float(v["value"]) for v in web["envVars"] if v["key"] == "SHUTDOWN_GRACE_S")
    if web["plan"] == "free":
        assert "maxShutdownDelaySeconds" not in web  # rejected by Render on the free plan
    delay = web.get("maxShutdownDelaySeconds", RENDER_DEFAULT_SHUTDOWN_DELAY_S)
    assert delay > grace + 5


def test_render_database_is_private_and_matches_the_reference() -> None:
    (db,) = blueprint()["databases"]
    assert db["ipAllowList"] == []
    referenced = {v["fromDatabase"]["name"] for v in web_env() if "fromDatabase" in v}
    assert referenced == {db["name"]}


def test_container_ships_what_the_app_reads_at_run_time() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text()
    ignore = (ROOT / ".dockerignore").read_text()
    for path in ("alembic.ini", "migrations", "data/demo", "data/demo_cache"):
        assert f"COPY --chown=root:root {path} " in dockerfile
        assert f"!{path}" in ignore
    assert "USER app:app" in dockerfile
    assert "\n.env\n" in ignore
