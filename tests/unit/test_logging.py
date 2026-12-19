from __future__ import annotations

import json

import pytest
import structlog

from tally_recon.logging import REDACTED, configure_logging, scrub, scrub_secrets


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("key sk-abcdefghijklmnop end", f"key {REDACTED} end"),
        ("lf-0123456789abcdef", REDACTED),
        ("postgresql://app:hunter2@db:5432/x", f"postgresql://app:{REDACTED}@db:5432/x"),
        ("sk-short", "sk-short"),  # too short to be a key
        ("plain text", "plain text"),
        (42, 42),
    ],
)
def test_scrub_values(value: object, expected: object) -> None:
    assert scrub(value) == expected


def test_scrub_nested_structures_and_secret_keys() -> None:
    event = {
        "openai_api_key": "anything",
        "langfuse_secret": "x",
        "database_url": "sqlite:///ok.db",
        "nested": {"password": "p", "items": ("sk-abcdefghijklmnop", 1)},
        "keyboard": "not a secret",  # 'key' inside a word does not match
    }
    out = scrub_secrets(None, "info", dict(event))
    assert out["openai_api_key"] == REDACTED
    assert out["langfuse_secret"] == REDACTED
    assert out["database_url"] == REDACTED
    assert out["nested"] == {"password": REDACTED, "items": (REDACTED, 1)}
    assert out["keyboard"] == "not a secret"


def test_configured_logger_emits_scrubbed_json(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", json=True)
    try:
        structlog.get_logger("t").info("boot", api_key="sk-abcdefghijklmnop", n=1)
        structlog.get_logger("t").debug("hidden")
        lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    finally:
        structlog.reset_defaults()
    assert len(lines) == 1
    assert lines[0]["event"] == "boot" and lines[0]["api_key"] == REDACTED
    assert lines[0]["level"] == "info" and "timestamp" in lines[0]
