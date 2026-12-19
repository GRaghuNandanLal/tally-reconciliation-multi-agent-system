"""Startup config: fail fast with names, never values."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from tally_recon.config import AppEnv, LLMProvider, Settings, load_settings
from tally_recon.errors import ConfigError, ErrorCode

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate tests from the developer's shell environment."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def test_mock_provider_needs_no_secrets() -> None:
    settings = load_settings(_env_file=None, llm_provider="mock")
    assert settings.llm_provider is LLMProvider.MOCK
    assert settings.app_env is AppEnv.LOCAL
    assert settings.tracing_enabled is False


def test_openai_provider_lists_every_missing_variable() -> None:
    with pytest.raises(ConfigError) as exc_info:
        load_settings(_env_file=None)

    detail = exc_info.value.detail
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "LLM_INPUT_PRICE_PER_MTOK_USD",
        "LLM_OUTPUT_PRICE_PER_MTOK_USD",
    ):
        assert name in detail
    assert exc_info.value.code is ErrorCode.CONFIG_INVALID


def test_config_error_never_echoes_secret_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-super-secret")
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:hunter2@db/x")
    monkeypatch.setenv("RUN_TOKEN_BUDGET", "-5")

    with pytest.raises(ConfigError) as exc_info:
        load_settings(_env_file=None)

    text = str(exc_info.value)
    assert "RUN_TOKEN_BUDGET" in text
    assert "sk-test-super-secret" not in text
    assert "hunter2" not in text
    assert "-5" not in text


def test_valid_openai_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL", "some-model")
    monkeypatch.setenv("LLM_INPUT_PRICE_PER_MTOK_USD", "0.40")
    monkeypatch.setenv("LLM_OUTPUT_PRICE_PER_MTOK_USD", "1.60")

    settings = load_settings(_env_file=None)

    assert settings.llm_input_price_per_mtok_usd == Decimal("0.40")
    assert "sk-test" not in repr(settings)  # SecretStr masks it


def test_production_guard_rails_report_every_problem_at_once() -> None:
    with pytest.raises(ConfigError) as exc_info:
        load_settings(_env_file=None, app_env="production", llm_provider="mock")

    detail = exc_info.value.detail
    assert "LLM_PROVIDER=mock is not allowed" in detail
    assert "DATABASE_URL must be PostgreSQL" in detail
    assert "PUBLIC_BASE_URL must use https" in detail


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"llm_backoff_base_s": 10, "llm_backoff_max_s": 1}, "LLM_BACKOFF_MAX_S"),
        ({"llm_call_timeout_s": 60, "run_timeout_s": 30}, "RUN_TIMEOUT_S"),
        ({"langfuse_public_key": "pk"}, "must be set together"),
        ({"public_base_url": "http://x.test/path"}, "PUBLIC_BASE_URL"),
        ({"match_price_tolerance_pct": 75}, "MATCH_PRICE_TOLERANCE_PCT"),
    ],
)
def test_cross_field_and_range_rules(overrides: dict[str, object], expected: str) -> None:
    with pytest.raises(ConfigError, match=expected):
        load_settings(_env_file=None, llm_provider="mock", **overrides)


def test_env_example_parses_and_documents_required_keys() -> None:
    """`.env.example` must stay loadable: inline comments stripped, blanks treated as unset."""
    example = REPO_ROOT / ".env.example"

    with pytest.raises(ConfigError, match="OPENAI_API_KEY is required"):
        load_settings(_env_file=example)

    settings = load_settings(_env_file=example, llm_provider="mock")
    assert settings.max_upload_bytes == 5 * 1024 * 1024
    assert settings.daily_spend_cap_usd == Decimal("2.00")
    assert settings.demo_mode is True


def test_every_setting_is_documented_in_env_example() -> None:
    text = (REPO_ROOT / ".env.example").read_text()
    missing = [n.upper() for n in Settings.model_fields if f"{n.upper()}=" not in text]
    assert missing == []


def test_tolerances_built_from_settings() -> None:
    settings = load_settings(_env_file=None, llm_provider="mock", match_price_tolerance_pct="1.5")
    assert settings.tolerances.price_pct == Decimal("1.5")
    assert settings.tolerances.quantity_abs == Decimal("0")


@pytest.mark.parametrize(
    "url",
    [
        "postgres://u:p@db.internal/tally",
        "postgresql://u:p@db.internal/tally",
        "postgresql+psycopg://u:p@db.internal/tally",
    ],
)
def test_platform_postgres_urls_use_the_async_driver(url: str) -> None:
    settings = load_settings(_env_file=None, llm_provider="mock", database_url=url)
    assert settings.database_url.get_secret_value() == "postgresql+psycopg://u:p@db.internal/tally"


def test_sqlite_urls_are_left_alone() -> None:
    url = "sqlite+aiosqlite:///./var/x.db"
    settings = load_settings(_env_file=None, llm_provider="mock", database_url=url)
    assert settings.database_url.get_secret_value() == url


def test_render_external_url_fills_in_the_public_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RENDER_EXTERNAL_URL", "https://tally-recon.onrender.com")
    assert load_settings(_env_file=None, llm_provider="mock").public_base_url == (
        "https://tally-recon.onrender.com"
    )
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://tally.example.com")
    assert load_settings(_env_file=None, llm_provider="mock").public_base_url == (
        "https://tally.example.com"
    )


def test_render_git_commit_must_look_like_a_sha(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RENDER_GIT_COMMIT", "0123abc")
    assert load_settings(_env_file=None, llm_provider="mock").render_git_commit == "0123abc"
    monkeypatch.setenv("RENDER_GIT_COMMIT", "not a sha; rm -rf")
    with pytest.raises(ConfigError, match="RENDER_GIT_COMMIT"):
        load_settings(_env_file=None, llm_provider="mock")


def test_openai_base_url_must_be_https_in_production() -> None:
    common = {
        "_env_file": None, "app_env": "production", "llm_provider": "openai",
        "openai_api_key": "k", "openai_model": "m",
        "llm_input_price_per_mtok_usd": "0", "llm_output_price_per_mtok_usd": "0",
        "database_url": "postgresql://u:p@db/x", "public_base_url": "https://app.example.com",
    }  # fmt: skip
    ok = load_settings(**common, openai_base_url="https://api.groq.com/openai/v1")
    assert ok.openai_base_url == "https://api.groq.com/openai/v1"
    assert ok.llm_input_price_per_mtok_usd == Decimal("0")  # free providers price at zero
    with pytest.raises(ConfigError, match="OPENAI_BASE_URL must use https"):
        load_settings(**common, openai_base_url="http://api.groq.com/openai/v1")
    with pytest.raises(ConfigError, match="OPENAI_BASE_URL"):
        load_settings(_env_file=None, llm_provider="mock", openai_base_url="not a url")
