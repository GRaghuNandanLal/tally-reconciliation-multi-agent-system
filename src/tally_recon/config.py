"""Application configuration, loaded from environment variables and validated at startup.

``load_settings()`` is called once during app startup. Any missing or invalid value
raises :class:`~tally_recon.errors.ConfigError` naming the offending variables
(never their values), and the process exits before serving traffic.
"""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import (
    Field,
    PositiveFloat,
    PositiveInt,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from tally_recon.errors import ConfigError
from tally_recon.schemas.matching import MatchTolerances

NonNegativeDecimal = Annotated[Decimal, Field(ge=0)]


class AppEnv(StrEnum):
    LOCAL = "local"
    TEST = "test"
    PRODUCTION = "production"


class LLMProvider(StrEnum):
    OPENAI = "openai"
    MOCK = "mock"  # deterministic fake used by tests, CI and the eval smoke test


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # `OPENAI_MODEL=` in .env means "unset", not ""
        extra="ignore",
        frozen=True,
    )

    # Runtime
    app_env: AppEnv = AppEnv.LOCAL
    log_level: str = Field(default="INFO", pattern=r"^(DEBUG|INFO|WARNING|ERROR)$")
    public_base_url: str = Field(default="http://localhost:8000", pattern=r"^https?://[^/\s]+$")
    """The app's own origin (CORS, cookies). On Render, ``RENDER_EXTERNAL_URL`` is used
    when ``PUBLIC_BASE_URL`` is not set, so a new service needs no manual value."""
    render_external_url: str | None = None
    """Set by Render to the service's ``onrender.com`` URL. Read only as that fallback."""
    render_git_commit: str | None = Field(default=None, pattern=r"^[0-9a-f]{7,40}$")
    """Set by Render to the deployed commit. ``/healthz`` reports it, so the post-deploy
    smoke test can tell when the new version is the one answering."""
    demo_mode: bool = True
    host: str = "127.0.0.1"
    """Bind address. The container sets HOST=0.0.0.0; local runs stay on loopback."""
    port: Annotated[int, Field(ge=1, le=65535)] = 8000
    """Render injects PORT."""
    trusted_proxy_ips: str = "127.0.0.1"
    """Proxies whose X-Forwarded-For is believed (comma-separated, or * behind a
    platform load balancer). Decides the client IP used for rate limiting."""
    shutdown_grace_s: PositiveFloat = 10.0
    """How long shutdown waits for cancelled runs to record their final status."""

    # Database
    database_url: SecretStr = SecretStr("sqlite+aiosqlite:///./var/tally_recon.db")
    db_connect_retries: PositiveInt = 5
    db_connect_backoff_s: PositiveFloat = 1.0

    @field_validator("database_url", mode="before")
    @classmethod
    def _async_postgres_driver(cls, value: object) -> object:
        """Platforms hand out ``postgres://`` / ``postgresql://`` URLs; SQLAlchemy would read
        those as the psycopg2 driver, which is not installed. Use psycopg 3 (async)."""
        raw = value.get_secret_value() if isinstance(value, SecretStr) else value
        if isinstance(raw, str):
            for scheme in ("postgres://", "postgresql://"):
                if raw.startswith(scheme):
                    return SecretStr("postgresql+psycopg://" + raw.removeprefix(scheme))
        return value

    # LLM
    llm_provider: LLMProvider = LLMProvider.OPENAI
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = Field(default=None, pattern=r"^https?://[^\s]+$")
    """Any OpenAI-compatible Chat Completions endpoint (e.g. Groq's); unset = OpenAI.
    It must support ``response_format`` json_schema with ``strict: true``."""
    openai_model: str | None = None
    openai_fallback_model: str | None = None
    llm_input_price_per_mtok_usd: NonNegativeDecimal | None = None
    llm_output_price_per_mtok_usd: NonNegativeDecimal | None = None
    llm_call_timeout_s: PositiveFloat = 30.0
    run_timeout_s: PositiveFloat = 300.0
    llm_max_retries: Annotated[int, Field(ge=0, le=6)] = 3
    llm_backoff_base_s: PositiveFloat = 0.5
    llm_backoff_max_s: PositiveFloat = 8.0
    circuit_breaker_failure_threshold: PositiveInt = 5
    circuit_breaker_cooldown_s: PositiveFloat = 60.0
    run_token_budget: PositiveInt = 60_000
    daily_spend_cap_usd: NonNegativeDecimal = Decimal("2.00")

    # Upload limits
    max_upload_bytes: PositiveInt = 5 * 1024 * 1024
    max_pages: PositiveInt = 10
    max_text_chars: PositiveInt = 60_000
    max_ocr_pages: PositiveInt = 3
    """Scanned pages per document. Reading a picture is far slower than reading text."""
    ocr_command: str = "tesseract"
    ocr_timeout_s: PositiveFloat = 60.0
    """Per page and pass."""
    rate_limit_runs_per_minute: PositiveInt = 5

    # Demo samples and streaming
    demo_dir: Path = Path("data/demo")
    demo_cache_dir: Path = Path("data/demo_cache")
    """Recorded model responses for the demo samples (see ``llm/replay.py``)."""
    replay_pacing_s: Annotated[float, Field(ge=0, le=5)] = 0.4
    """Pause per cached model response when a sample replays, so the timeline is
    watchable. A presentation setting, not a measurement of anything."""
    sse_max_duration_s: PositiveFloat = 600.0
    """An event stream closes after this long; the browser reconnects with Last-Event-ID."""

    # Matching tolerances
    match_price_tolerance_pct: Annotated[Decimal, Field(ge=0, le=50)] = Decimal("2.0")
    match_qty_tolerance: Annotated[Decimal, Field(ge=0)] = Decimal("0")
    match_amount_tolerance: Annotated[Decimal, Field(ge=0)] = Decimal("0.01")
    match_duplicate_window_days: PositiveInt = 30

    # Tracing: optional, JSON logs are used when keys are absent
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _platform_url_fallback(cls, data: object) -> object:
        if isinstance(data, dict) and not data.get("public_base_url"):
            fallback = data.get("render_external_url")
            if fallback:
                return {**data, "public_base_url": fallback}
        return data

    @model_validator(mode="after")
    def _check_cross_field_rules(self) -> Self:
        problems: list[str] = []

        if self.llm_provider is LLMProvider.OPENAI:
            required = {
                "OPENAI_API_KEY": self.openai_api_key,
                "OPENAI_MODEL": self.openai_model,
                "LLM_INPUT_PRICE_PER_MTOK_USD": self.llm_input_price_per_mtok_usd,
                "LLM_OUTPUT_PRICE_PER_MTOK_USD": self.llm_output_price_per_mtok_usd,
            }
            problems.extend(
                f"{name} is required when LLM_PROVIDER=openai"
                for name, value in required.items()
                if _is_blank(value)
            )

        if self.app_env is AppEnv.PRODUCTION:
            if self.llm_provider is LLMProvider.MOCK:
                problems.append("LLM_PROVIDER=mock is not allowed when APP_ENV=production")
            if not self.database_url.get_secret_value().startswith("postgresql"):
                problems.append("DATABASE_URL must be PostgreSQL when APP_ENV=production")
            if not self.public_base_url.startswith("https://"):
                problems.append("PUBLIC_BASE_URL must use https when APP_ENV=production")
            if self.openai_base_url and not self.openai_base_url.startswith("https://"):
                problems.append("OPENAI_BASE_URL must use https when APP_ENV=production")

        if self.llm_backoff_max_s < self.llm_backoff_base_s:
            problems.append("LLM_BACKOFF_MAX_S must be >= LLM_BACKOFF_BASE_S")
        if self.run_timeout_s < self.llm_call_timeout_s:
            problems.append("RUN_TIMEOUT_S must be >= LLM_CALL_TIMEOUT_S")
        if bool(self.langfuse_public_key) != bool(self.langfuse_secret_key):
            problems.append("LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY must be set together")

        if problems:
            raise ValueError("; ".join(problems))
        return self

    @property
    def tracing_enabled(self) -> bool:
        return self.langfuse_public_key is not None and self.langfuse_secret_key is not None

    @property
    def tolerances(self) -> MatchTolerances:
        return MatchTolerances(
            price_pct=self.match_price_tolerance_pct,
            quantity_abs=self.match_qty_tolerance,
            amount_abs=self.match_amount_tolerance,
            duplicate_window_days=self.match_duplicate_window_days,
        )


def _is_blank(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, SecretStr):
        return not value.get_secret_value().strip()
    if isinstance(value, str):
        return not value.strip()
    return False


def load_settings(**overrides: object) -> Settings:
    """Build settings or raise ``ConfigError`` listing every problem.

    The error lists variable names and rule descriptions only. Input values are
    never echoed, because they may be secrets.
    """
    try:
        return Settings(**overrides)  # type: ignore[arg-type]
    except ValidationError as exc:
        problems = []
        for err in exc.errors(include_input=False, include_url=False):
            loc = ".".join(str(p).upper() for p in err["loc"])
            msg = err["msg"].removeprefix("Value error, ")
            problems.append(f"{loc}: {msg}" if loc else msg)
        raise ConfigError("Invalid configuration -> " + " | ".join(problems)) from None
