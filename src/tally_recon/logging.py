"""Structured JSON logs (structlog), with a last-line-of-defence secret scrubber.

Context variables (``request_id``, ``run_id``) bound with
``structlog.contextvars.bind_contextvars`` appear on every line. Code never logs prompts,
document text or raw model output; the scrubber additionally masks values under
secret-looking keys and API-key-shaped strings in case something slips through.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog

REDACTED = "[REDACTED]"
_SECRET_KEY = re.compile(
    r"(?:^|_)(?:api_?key|secret|password|authorization|dsn|database_url)$", re.I
)
_SECRET_VALUE = re.compile(r"\b(?:sk|pk|lf)-[A-Za-z0-9_\-]{10,}\b")
_URL_PASSWORD = re.compile(r"(?P<scheme>[a-z][a-z0-9+.\-]*://[^:/@\s]+:)[^@\s]+@", re.I)


def scrub(value: Any) -> Any:
    if isinstance(value, str):
        value = _SECRET_VALUE.sub(REDACTED, value)
        return _URL_PASSWORD.sub(rf"\g<scheme>{REDACTED}@", value)
    if isinstance(value, dict):
        return {k: REDACTED if _SECRET_KEY.search(str(k)) else scrub(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(scrub(v) for v in value)
    return value


def scrub_secrets(
    _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    for key in list(event_dict):
        event_dict[key] = REDACTED if _SECRET_KEY.search(key) else scrub(event_dict[key])
    return event_dict


def configure_logging(level: str = "INFO", *, json: bool = True) -> None:
    """Call once at process start."""
    renderer: Any = structlog.processors.JSONRenderer() if json else structlog.dev.ConsoleRenderer()
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            scrub_secrets,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelNamesMapping()[level]),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )
