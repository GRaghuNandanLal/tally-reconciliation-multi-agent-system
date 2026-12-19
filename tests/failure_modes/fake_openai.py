"""A fake OpenAI HTTP endpoint (``httpx2.MockTransport``) for failure-mode tests.

The real SDK, the real ``OpenAIProvider`` exception mapping and the real resilience
wrapper all run; only the network is replaced. Each test scripts the HTTP responses.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import httpx2

from tally_recon.llm.breaker import BreakerRegistry
from tally_recon.llm.budget import MemorySpendLedger, Prices, SpendLedger
from tally_recon.llm.client import LLMPolicy, ResilientLLM
from tally_recon.llm.provider import OpenAIProvider

Reply = httpx2.Response | Exception | Callable[[httpx2.Request], httpx2.Response]


def completion(
    content: str | None,
    *,
    refusal: str | None = None,
    finish_reason: str = "stop",
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
    model: str = "primary-model",
) -> httpx2.Response:
    body = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content, "refusal": refusal},
                "finish_reason": finish_reason,
                "logprobs": None,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    return httpx2.Response(200, json=body)


def json_reply(model: Any, **kwargs: Any) -> httpx2.Response:
    return completion(model.model_dump_json(), **kwargs)


def error(status: int, headers: dict[str, str] | None = None) -> httpx2.Response:
    return httpx2.Response(
        status, headers=headers, json={"error": {"message": "fault injected", "type": "x"}}
    )


@dataclass
class FakeOpenAI:
    replies: deque[Reply] = field(default_factory=deque)
    requests: list[dict[str, Any]] = field(default_factory=list)

    def script(self, *replies: Reply) -> FakeOpenAI:
        self.replies.extend(replies)
        return self

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        if not self.replies:
            raise AssertionError("fake OpenAI: no scripted reply left")
        reply = self.replies.popleft()
        if isinstance(reply, Exception):
            raise reply
        if callable(reply) and not isinstance(reply, httpx2.Response):
            return reply(request)
        return reply

    @property
    def models(self) -> list[str]:
        return [r["model"] for r in self.requests]

    def provider(self) -> OpenAIProvider:
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(self.handler))
        return OpenAIProvider(
            api_key="sk-test-not-real", base_url="https://fake.invalid/v1", http_client=client
        )


@dataclass
class Sleeps:
    calls: list[float] = field(default_factory=list)

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def resilient(
    fake: FakeOpenAI,
    *,
    fallback: str | None = None,
    max_retries: int = 2,
    threshold: int = 5,
    ledger: SpendLedger | None = None,
    daily_cap: str = "10",
    sleeps: Sleeps | None = None,
    clock: Callable[[], float] | None = None,
    breakers: BreakerRegistry | None = None,
    provider: Any = None,
) -> ResilientLLM:
    policy = LLMPolicy(
        primary_model="primary-model",
        fallback_model=fallback,
        call_timeout_s=5.0,
        max_retries=max_retries,
        backoff_base_s=0.5,
        backoff_max_s=4.0,
        prices=Prices(Decimal("1.00"), Decimal("4.00")),
        daily_cap_usd=Decimal(daily_cap),
    )
    kwargs: dict[str, Any] = {}
    if clock is not None:
        kwargs["clock"] = clock
    return ResilientLLM(
        provider or fake.provider(),
        policy,
        ledger=ledger or MemorySpendLedger(),
        breakers=breakers or BreakerRegistry(failure_threshold=threshold, cooldown_s=30, **kwargs),
        sleep=sleeps or Sleeps(),
        **kwargs,
    )


def times(reply: Reply, n: int) -> Iterable[Reply]:
    return [reply] * n
