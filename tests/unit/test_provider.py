from __future__ import annotations

import email.utils

import httpx2
import openai
import pytest
from pydantic import BaseModel, ConfigDict

from tally_recon.errors import (
    LLMAuthFailed,
    LLMRateLimited,
    LLMRefusal,
    LLMRequestRejected,
    LLMTimeout,
    LLMUnavailable,
)
from tally_recon.llm.provider import (
    dumps_compact,
    map_openai_error,
    parse_retry_after,
    strict_json_schema,
)
from tally_recon.schemas.llm import (
    LLMEmailDraft,
    LLMExceptionAnalysis,
    LLMGoodsReceipt,
    LLMInvoice,
    LLMPurchaseOrder,
)
from tests.failure_modes.fake_openai import FakeOpenAI, completion

REQUEST = httpx2.Request("POST", "https://fake.invalid/v1/chat/completions")


@pytest.mark.parametrize(
    "schema", [LLMInvoice, LLMPurchaseOrder, LLMGoodsReceipt, LLMExceptionAnalysis, LLMEmailDraft]
)
def test_every_wire_schema_is_strict_mode_compatible(schema: type[BaseModel]) -> None:
    js = strict_json_schema(schema)
    assert js["additionalProperties"] is False


def test_non_strict_schemas_are_refused_not_rewritten() -> None:
    class Loose(BaseModel):
        name: str
        note: str = ""

    class Open(BaseModel):
        model_config = ConfigDict(extra="allow")
        name: str

    for schema in (Loose, Open):
        with pytest.raises(ValueError, match="not strict-mode compatible"):
            strict_json_schema(schema)


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        (None, None),
        ({}, None),
        ({"Retry-After": "7"}, 7.0),
        ({"retry-after": "1.5"}, 1.5),
        ({"retry-after-ms": "250"}, 0.25),
        ({"retry-after-ms": "junk", "retry-after": "3"}, 3.0),
        ({"retry-after-ms": "-5", "retry-after": "3"}, 3.0),
        ({"retry-after": "-1"}, None),
        ({"retry-after": "inf"}, None),
        ({"retry-after": "soon"}, None),
    ],
)
def test_retry_after_parsing(headers: dict[str, str] | None, expected: float | None) -> None:
    assert parse_retry_after(headers) == expected


def test_retry_after_http_date_is_relative_to_now() -> None:
    now = 1_800_000_000.0
    header = email.utils.formatdate(now + 12, usegmt=True)
    assert parse_retry_after({"retry-after": header}, now=now) == 12.0
    past = email.utils.formatdate(now - 60, usegmt=True)
    assert parse_retry_after({"retry-after": past}, now=now) == 0.0


def status_error(status: int, headers: dict[str, str] | None = None) -> openai.APIStatusError:
    response = httpx2.Response(status, headers=headers, request=REQUEST)
    cls = {429: openai.RateLimitError, 401: openai.AuthenticationError}.get(
        status, openai.APIStatusError
    )
    return cls("Prompt was: CONFIDENTIAL", response=response, body=None)


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (openai.APITimeoutError(request=REQUEST), LLMTimeout),
        (openai.APIConnectionError(request=REQUEST), LLMUnavailable),
        (status_error(429, {"retry-after": "4"}), LLMRateLimited),
        (status_error(401), LLMAuthFailed),
        (status_error(403), LLMAuthFailed),
        (status_error(408), LLMUnavailable),
        (status_error(500), LLMUnavailable),
        (status_error(400), LLMRequestRejected),
        (openai.ContentFilterFinishReasonError(), LLMRefusal),
        (openai.OpenAIError("other"), LLMUnavailable),
    ],
)
def test_sdk_errors_map_to_the_taxonomy_without_provider_text(
    exc: openai.OpenAIError, expected: type[Exception]
) -> None:
    mapped = map_openai_error(exc)
    assert type(mapped) is expected
    assert "CONFIDENTIAL" not in mapped.detail


def test_rate_limit_carries_retry_after() -> None:
    mapped = map_openai_error(status_error(429, {"retry-after": "4"}))
    assert isinstance(mapped, LLMRateLimited) and mapped.retry_after_s == 4.0


async def test_request_uses_strict_structured_outputs_and_no_sdk_retries() -> None:
    fake = FakeOpenAI().script(completion('{"a": 1}', prompt_tokens=11, completion_tokens=3))
    provider = fake.provider()
    raw = await provider.complete(
        model="m", system="sys", user="usr", schema_name="LLMInvoice",
        json_schema={"type": "object"}, max_output_tokens=123, timeout_s=9,
    )  # fmt: skip
    sent = fake.requests[0]
    assert sent["response_format"]["json_schema"] == {
        "name": "LLMInvoice", "schema": {"type": "object"}, "strict": True,
    }  # fmt: skip
    assert sent["max_completion_tokens"] == 123
    assert [m["role"] for m in sent["messages"]] == ["system", "user"]
    assert (raw.content, raw.input_tokens, raw.output_tokens) == ('{"a": 1}', 11, 3)
    assert provider._client.max_retries == 0


async def test_empty_choices_is_unavailable() -> None:
    body = completion("x").json() | {"choices": []}
    fake = FakeOpenAI().script(httpx2.Response(200, json=body))
    with pytest.raises(LLMUnavailable, match="no choices"):
        await fake.provider().complete(
            model="m", system="s", user="u", schema_name="X", json_schema={},
            max_output_tokens=1, timeout_s=1,
        )  # fmt: skip


def test_dumps_compact_keeps_unicode() -> None:
    assert dumps_compact({"a": ["€", 1]}) == '{"a":["€",1]}'
