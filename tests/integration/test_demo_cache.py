"""Every demo cassette still matches the prompts the code builds today.

A miss here means prompt-building code changed since the cassettes were recorded: run
``uv run python scripts/record_demo_cache.py`` (add ``--live`` with an API key) and commit
the result. Each sample must also still show exactly the findings its card promises.
"""

from __future__ import annotations

import pytest

from tally_recon.llm.replay import ReplayLLM
from tally_recon.runtime import open_runtime
from tally_recon.samples import SampleLibrary
from tally_recon.schemas.run import RunStatus
from tests.http_support import ROOT, SettingsFactory
from tests.support import decide_all

SAMPLE_IDS = [s.id for s in SampleLibrary.load(ROOT / "data" / "demo").list()]


@pytest.mark.parametrize("sample_id", SAMPLE_IDS)
async def test_cassette_replays_the_whole_run_without_a_miss(
    make_settings: SettingsFactory, sample_id: str
) -> None:
    async with open_runtime(make_settings()) as rt:
        assert isinstance(rt.llm, ReplayLLM)
        sample = rt.samples.get(sample_id)
        submitted = await rt.service.submit(sample.uploads, sample=True)
        status = await rt.service.execute(submitted.run_id, sample.uploads, sample_id=sample_id)
        if status is RunStatus.AWAITING_APPROVAL:
            await decide_all(rt.service, submitted.run_id)
            status = await rt.service.finalize(submitted.run_id)
        state = await rt.service.get_state(submitted.run_id)

    assert rt.llm.misses == 0, "stale cassette: re-record with scripts/record_demo_cache.py"
    assert rt.llm.hits > 0
    assert status is RunStatus.COMPLETED
    assert state.match is not None
    found = sorted({d.type.value for d in state.match.discrepancies})
    assert found == sorted(sample.info.expected_findings)
    if state.review_items:
        assert state.email_draft is not None
        assert state.email_draft.generated_by == "llm"
