from __future__ import annotations

import asyncio
from dataclasses import replace
from decimal import Decimal
from typing import Any

import pytest

from tally_recon.config import load_settings
from tally_recon.errors import LLMTimeout
from tally_recon.llm import client as client_module
from tally_recon.llm.base import LLMRequest
from tally_recon.llm.budget import LLMCallRecord, MemorySpendLedger
from tally_recon.llm.client import LLMPolicy, ResilientLLM, create_llm
from tally_recon.llm.provider import OpenAIProvider
from tally_recon.schemas.llm import LLMExceptionAnalysis
from tests.failure_modes.fake_openai import FakeOpenAI, json_reply, resilient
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
