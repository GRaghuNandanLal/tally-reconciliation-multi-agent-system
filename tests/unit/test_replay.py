"""Cassette replay: only sample runs replay, and only their own recordings."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from tally_recon.errors import LLMUnavailable
from tally_recon.llm.base import LLMRequest, LLMResponse
from tally_recon.llm.replay import (
    Cassette,
    RecordingLLM,
    ReplayLLM,
    ResponseCache,
    model_name_of,
    replay_scope,
    request_key,
)
from tally_recon.schemas.common import LLMUsage


class Answer(BaseModel):
    value: int


class Live:
    model_name = "live-model"

    def __init__(self) -> None:
        self.calls = 0

    async def complete[T: BaseModel](self, request: LLMRequest[T]) -> LLMResponse[T]:
        self.calls += 1
        parsed = request.schema.model_validate({"value": 99})
        return LLMResponse(parsed=parsed, model="live-model", usage=LLMUsage(calls=1))


def request(user: str = "invoice text") -> LLMRequest[Answer]:
    return LLMRequest(schema=Answer, system="system", user=user, node="extraction")


async def cassette_for(sample_id: str, *requests: LLMRequest[Answer]) -> Cassette:
    recorder = RecordingLLM(Live())
    for r in requests:
        await recorder.complete(r)
    return recorder.cassette(sample_id, recorded_with="live-model")


def test_request_key_covers_schema_and_both_prompts() -> None:
    base = request_key(request())
    assert len(base) == 64
    assert request_key(request()) == base
    assert request_key(request("other text")) != base
    other_system = LLMRequest(schema=Answer, system="changed", user="invoice text", node="x")
    assert request_key(other_system) != base


async def test_recording_keeps_responses_sorted_by_key() -> None:
    cassette = await cassette_for("s1", request("b"), request("a"), request("c"))
    keys = [e.key for e in cassette.entries]
    assert keys == sorted(keys)
    assert {e.schema_name for e in cassette.entries} == {"Answer"}
    assert cassette.entries[0].response == {"value": 99}
    assert model_name_of(RecordingLLM(Live())) == "live-model"


async def test_sample_run_replays_its_own_cassette_for_free() -> None:
    cache = ResponseCache()
    cache.add(await cassette_for("s1", request()))
    live = Live()
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    llm = ReplayLLM(cache, live, pacing_s=0.4, sleep=sleep)
    with replay_scope("s1"):
        response = await llm.complete(request())
    assert response.parsed == Answer(value=99)
    assert response.model == "cached:live-model"
    assert response.usage == LLMUsage()
    assert (llm.hits, llm.misses, live.calls) == (1, 0, 0)
    assert slept == [0.4]  # paced, so the live timeline is watchable


async def test_uploads_never_replay_even_identical_requests() -> None:
    cache = ResponseCache()
    cache.add(await cassette_for("s1", request()))
    live = Live()
    llm = ReplayLLM(cache, live)
    response = await llm.complete(request())  # no replay scope: an upload
    assert response.model == "live-model"
    assert (llm.hits, llm.misses, live.calls) == (0, 0, 1)


async def test_a_sample_never_replays_another_samples_recording() -> None:
    cache = ResponseCache()
    cache.add(await cassette_for("s1", request()))
    live = Live()
    llm = ReplayLLM(cache, live)
    with replay_scope("s2"):
        await llm.complete(request())
    assert (llm.hits, llm.misses, live.calls) == (0, 1, 1)


async def test_miss_without_a_live_model_is_llm_unavailable() -> None:
    llm = ReplayLLM(ResponseCache(), None)
    assert llm.live is False
    assert llm.model_name == "replay-only"
    with replay_scope("s1"), pytest.raises(LLMUnavailable):
        await llm.complete(request())
    with pytest.raises(LLMUnavailable):
        await llm.complete(request())


async def test_cached_responses_are_validated_before_use() -> None:
    cassette = await cassette_for("s1", request())
    entry = cassette.entries[0].model_copy(update={"response": {"value": "not a number"}})
    cache = ResponseCache()
    cache.add(cassette.model_copy(update={"entries": (entry,)}))
    with replay_scope("s1"), pytest.raises(ValidationError):
        await ReplayLLM(cache, None).complete(request())


def test_scope_is_restored_after_use() -> None:
    from tally_recon.llm import replay

    with replay_scope("s1"):
        with replay_scope(None):
            assert replay._replaying.get() is None
        assert replay._replaying.get() == "s1"
    assert replay._replaying.get() is None


def test_cache_loads_a_folder_and_tolerates_a_missing_one(tmp_path: Path) -> None:
    assert ResponseCache.load(tmp_path / "nope").entries == {}
    loaded = ResponseCache.load(Path(__file__).resolve().parents[2] / "data" / "demo_cache")
    assert len(loaded.entries) == 8
    assert set(loaded.recorded_with.values()) == {"offline-oracle"}
