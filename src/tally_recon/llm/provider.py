"""Provider adapter: one raw structured-output call, every failure mapped to an ``LLMError``.

This layer does no retrying, no budgeting and no validation; ``llm.client`` does. The
OpenAI SDK's own retries are disabled (``max_retries=0``) so there is exactly one retry
policy in the system.
"""

from __future__ import annotations

import email.utils
import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import httpx2
import openai
from openai import AsyncOpenAI
from pydantic import BaseModel

from tally_recon.errors import (
    LLMAuthFailed,
    LLMError,
    LLMRateLimited,
    LLMRefusal,
    LLMRequestRejected,
    LLMTimeout,
    LLMUnavailable,
)


@dataclass(frozen=True)
class RawCompletion:
    """What came back from one provider call, before schema validation."""

    model: str
    content: str | None
    refusal: str | None
    finish_reason: str | None
    input_tokens: int
    output_tokens: int


class ChatProvider(Protocol):
    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        schema_name: str,
        json_schema: dict[str, Any],
        max_output_tokens: int,
        timeout_s: float,
    ) -> RawCompletion: ...


def strict_json_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """The wire schemas are designed for strict structured outputs (every field required,
    no extra keys); this checks that instead of silently rewriting the schema."""
    js = schema.model_json_schema()

    def check(node: Any, path: str) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                props = set(node.get("properties", {}))
                if (
                    node.get("additionalProperties") is not False
                    or set(node.get("required", [])) != props
                ):
                    raise ValueError(f"{schema.__name__}{path} is not strict-mode compatible")
            for key, value in node.items():
                check(value, f"{path}.{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                check(value, f"{path}[{i}]")

    check(js, "")
    return js


def parse_retry_after(
    headers: Mapping[str, str] | None, *, now: float | None = None
) -> float | None:
    """Seconds to wait from ``retry-after-ms`` / ``retry-after`` (seconds or HTTP date)."""
    if not headers:
        return None
    lowered = {k.lower(): v for k, v in headers.items()}
    if (ms := lowered.get("retry-after-ms")) is not None:
        try:
            value = float(ms) / 1000
        except ValueError:
            value = math.nan
        if math.isfinite(value) and value >= 0:
            return value
    raw = lowered.get("retry-after")
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        parsed = email.utils.parsedate_to_datetime(raw) if _looks_like_date(raw) else None
        if parsed is None:
            return None
        return max(0.0, parsed.timestamp() - (time.time() if now is None else now))
    return value if math.isfinite(value) and value >= 0 else None


def _looks_like_date(raw: str) -> bool:
    try:
        return email.utils.parsedate_tz(raw) is not None
    except (TypeError, ValueError):
        return False


def map_openai_error(exc: openai.OpenAIError) -> LLMError:
    """Translate an SDK exception into the taxonomy. ``detail`` carries the status and
    exception type only: provider messages can echo prompt content."""
    name = type(exc).__name__
    if isinstance(exc, openai.APITimeoutError):
        return LLMTimeout(name)
    if isinstance(exc, openai.APIConnectionError):
        return LLMUnavailable(name)
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        if status == 429:
            headers = dict(exc.response.headers) if exc.response is not None else None
            return LLMRateLimited(f"429 {name}", retry_after_s=parse_retry_after(headers))
        if status in (401, 403):
            return LLMAuthFailed(f"{status} {name}")
        if status >= 500 or status == 408:
            return LLMUnavailable(f"{status} {name}")
        return LLMRequestRejected(f"{status} {name}")
    if isinstance(exc, openai.ContentFilterFinishReasonError):
        return LLMRefusal(name)
    return LLMUnavailable(name)


class OpenAIProvider:
    """Chat Completions with ``response_format=json_schema`` (strict)."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None = None,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        self._client = AsyncOpenAI(
            api_key=api_key, base_url=base_url, max_retries=0, http_client=http_client
        )

    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        schema_name: str,
        json_schema: dict[str, Any],
        max_output_tokens: int,
        timeout_s: float,
    ) -> RawCompletion:
        try:
            response = await self._client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": schema_name, "schema": json_schema, "strict": True},
                },
                max_completion_tokens=max_output_tokens,
                timeout=timeout_s,
            )
        except openai.OpenAIError as exc:
            raise map_openai_error(exc) from None
        if not response.choices:
            raise LLMUnavailable("response had no choices")
        choice = response.choices[0]
        usage = response.usage
        return RawCompletion(
            model=response.model or model,
            content=choice.message.content,
            refusal=getattr(choice.message, "refusal", None),
            finish_reason=choice.finish_reason,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )


def dumps_compact(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
