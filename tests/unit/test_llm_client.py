from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from decimal import Decimal
from typing import Any

import httpx2
import pytest

from tally_recon.config import load_settings
from tally_recon.errors import LLMTimeout
from tally_recon.llm import client as client_module
from tally_recon.llm.base import LLMRequest
from tally_recon.llm.budget import LLMCallRecord, MemorySpendLedger
from tally_recon.llm.client import LLMPolicy, ResilientLLM, create_llm
from tally_recon.llm.provider import OpenAIProvider
from tally_recon.schemas.llm import LLMExceptionAnalysis
from tests.failure_modes.fake_openai import FakeOpenAI, completion, json_reply, resilient
from tests.failure_modes.test_llm_faults import ANSWER

REQUEST = LLMRequest(schema=LLMExceptionAnalysis, system="s", user="u", node="analyst")


def openai_settings(**overrides: Any) -> Any:
    values: dict[str, Any] = {
        "_env_file": None,
        "llm_provider": "openai",
        "openai_api_key": "sk-test-not-real",
        "openai_model": "primary-model",
        "llm_input_price_per_mtok_usd": "0.40",
        "llm_output_price_per_mtok_usd": "1.60",
    }
    return load_settings(**(values | overrides))


def test_policy_from_settings() -> None:
    policy = LLMPolicy.from_settings(openai_settings(openai_fallback_model="small-model"))
    assert policy.models == ("primary-model", "small-model")
    assert policy.prices.cost(1_000_000, 1_000_000) == Decimal("2.00")
    same = LLMPolicy.from_settings(openai_settings(openai_fallback_model="primary-model"))
    assert same.models == ("primary-model",)  # a fallback identical to the primary is dropped
    assert LLMPolicy.from_settings(openai_settings(), model="override").primary_model == "override"


def test_create_llm_wires_openai_with_the_settings_policy() -> None:
    llm = create_llm(
        openai_settings(circuit_breaker_failure_threshold=7), ledger=MemorySpendLedger()
    )
    assert isinstance(llm, ResilientLLM)
    assert isinstance(llm._provider, OpenAIProvider)
    assert llm.model_name == "primary-model"
    assert llm._breakers["primary-model"]._threshold == 7


def test_create_llm_defaults_to_openai_and_honours_a_compatible_base_url() -> None:
    default = create_llm(openai_settings(), ledger=MemorySpendLedger())
    assert isinstance(default._provider, OpenAIProvider)
    assert str(default._provider._client.base_url) == "https://api.openai.com/v1/"

    groq = create_llm(
        openai_settings(openai_base_url="https://api.groq.com/openai/v1"),
        ledger=MemorySpendLedger(),
    )
    assert isinstance(groq._provider, OpenAIProvider)
    assert str(groq._provider._client.base_url) == "https://api.groq.com/openai/v1/"


async def test_compatible_endpoint_receives_a_strict_json_schema_request() -> None:
    """What an OpenAI-compatible provider (Groq) is sent: its chat path, strict schema."""
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return completion(ANSWER.model_dump_json(), model="openai/gpt-oss-120b")

    provider = OpenAIProvider(
        api_key="gsk-test-not-real",
        base_url="https://api.groq.com/openai/v1",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    raw = await provider.complete(
        model="openai/gpt-oss-120b", system="s", user="u", schema_name="analysis",
        json_schema={"type": "object", "properties": {}, "required": [],
                     "additionalProperties": False},
        max_output_tokens=100, timeout_s=5,
    )  # fmt: skip
    (request,) = seen
    assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer gsk-test-not-real"
    body = json.loads(request.content)
    assert body["response_format"]["json_schema"]["strict"] is True
    assert raw.model == "openai/gpt-oss-120b"


async def test_create_llm_with_injected_provider_and_observers() -> None:
    seen: list[LLMCallRecord] = []

    async def observe(record: LLMCallRecord) -> None:
        seen.append(record)

    fake = FakeOpenAI().script(json_reply(ANSWER))
    llm = create_llm(
        openai_settings(), ledger=MemorySpendLedger(), observers=[observe], provider=fake.provider()
    )
    await llm.complete(REQUEST)
    assert [(r.node, r.outcome, r.model) for r in seen] == [("analyst", "ok", "primary-model")]


async def test_backstop_timeout_catches_a_provider_that_ignores_its_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(client_module, "BACKSTOP_GRACE_S", 0.0)

    class Hangs:
        async def complete(self, **kwargs: Any) -> Any:
            await asyncio.sleep(10)

    ledger = MemorySpendLedger()
    llm = resilient(FakeOpenAI(), max_retries=0, provider=Hangs(), ledger=ledger)
    llm._policy = replace(llm._policy, call_timeout_s=0.05)
    with pytest.raises(LLMTimeout):
        await llm.complete(REQUEST)
    assert [c.outcome for c in ledger.calls] == ["LLM_TIMEOUT"]
