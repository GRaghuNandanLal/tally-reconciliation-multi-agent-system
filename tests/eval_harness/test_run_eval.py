"""The harness end to end: the CLI and its files, reproducibility, the CI gate, and live
mode over a faked network (the real OpenAI SDK, provider and resilience wrapper)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import BaseModel

import run_eval
from datagen.echo import echo_goods_receipt, echo_invoice, echo_purchase_order
from datagen.offline import fact_based_analysis, fact_based_email
from evaluation.dataset import Dataset, EvalSet
from evaluation.report import OFFLINE_NOTE, pct, render
from evaluation.runner import Harness
from evaluation.scoring import EvalReport, build_report
from tally_recon.llm.base import LLMRequest
from tally_recon.schemas.llm import (
    LLMEmailDraft,
    LLMExceptionAnalysis,
    LLMGoodsReceipt,
    LLMInvoice,
    LLMPurchaseOrder,
)
from tests.failure_modes.fake_openai import FakeOpenAI, completion, error, times


@pytest.fixture(autouse=True)
def keep_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    """``main`` sets the global log level; other tests capture warnings."""
    monkeypatch.setattr(run_eval, "configure_logging", lambda *a, **k: None)


def cli(*args: str) -> int:
    return run_eval.main([*args, "--quiet"])


def load(out: Path) -> EvalReport:
    return EvalReport.model_validate_json((out / "results.json").read_bytes())


def without_timings(out: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((out / "results.json").read_bytes())
    data.pop("performance")
    return data


# --------------------------------------------------------------------------- #
# CLI, offline
# --------------------------------------------------------------------------- #
def test_cli_writes_json_and_markdown_from_the_same_report(
    small_dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "eval"
    assert cli("--data-dir", str(small_dataset_dir), "--out", str(out)) == 0
    report = load(out)
    assert report.meta.mode == "offline" and report.meta.model == "offline-oracle"
    assert report.meta.sets_evaluated == report.meta.sets_in_dataset == 5
    assert report.detection.overall.f1 == 1.0
    markdown = (out / "results.md").read_text()
    assert markdown == render(report)  # the markdown says nothing the JSON does not
    assert OFFLINE_NOTE in markdown
    assert pct(report.extraction.fields) in markdown
    assert "F1 1.0" in capsys.readouterr().out


def test_two_runs_on_the_same_seed_differ_only_in_timings(
    small_dataset_dir: Path, tmp_path: Path
) -> None:
    for name in ("a", "b"):
        assert cli("--data-dir", str(small_dataset_dir), "--out", str(tmp_path / name)) == 0
    assert without_timings(tmp_path / "a") == without_timings(tmp_path / "b")
    assert "generated_at" not in without_timings(tmp_path / "a")["meta"]


def test_limit_evaluates_the_first_sets_only(small_dataset_dir: Path, tmp_path: Path) -> None:
    assert cli("--data-dir", str(small_dataset_dir), "--out", str(tmp_path), "--limit", "2") == 0
    meta = load(tmp_path).meta
    assert (meta.sets_evaluated, meta.sets_in_dataset) == (2, 5)


def test_ci_gate(
    small_dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = ("--data-dir", str(small_dataset_dir), "--out", str(tmp_path))
    assert cli(*base, "--fail-under-f1", "1.0") == 0
    assert cli(*base, "--fail-under-f1", "1.01") == 1
    assert "FAIL: F1 1.0 (minimum 1.01)" in capsys.readouterr().out


def test_missing_dataset_exits_2_with_the_command_to_make_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli("--data-dir", str(tmp_path / "nope"), "--out", str(tmp_path)) == 2
    assert "generate_data.py" in capsys.readouterr().err
    assert not (tmp_path / "results.json").exists()


def test_live_mode_without_a_key_exits_2_naming_the_variable(
    small_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    code = cli("--mode", "live", "--data-dir", str(small_dataset_dir), "--out", str(tmp_path))
    assert code == 2
    err = capsys.readouterr().err
    assert err.startswith("CONFIG_INVALID") and "OPENAI_API_KEY" in err


# --------------------------------------------------------------------------- #
# Live mode over a faked network
# --------------------------------------------------------------------------- #
SCHEMAS: dict[str, type[BaseModel]] = {
    s.__name__: s
    for s in (LLMPurchaseOrder, LLMInvoice, LLMGoodsReceipt, LLMExceptionAnalysis, LLMEmailDraft)
}
PROMPT_TOKENS, COMPLETION_TOKENS = 1000, 100


def perfect_model(sets: Sequence[EvalSet]) -> Callable[[httpx2.Request], httpx2.Response]:
    """Answers each HTTP request the way a perfect model would, from the wire request alone."""

    def reply(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        name = body["response_format"]["json_schema"]["name"]
        system, user = (m["content"] for m in body["messages"])
        req = LLMRequest(schema=SCHEMAS[name], system=system, user=user, node="eval")
        parsed: BaseModel | None
        if name == "LLMExceptionAnalysis":
            parsed = fact_based_analysis(req)
        elif name == "LLMEmailDraft":
            parsed = fact_based_email(req)
        else:
            truth = next(s.truth for s in sets if s.truth.purchase_order.po_number in user)
            echo = {
                "LLMPurchaseOrder": echo_purchase_order,
                "LLMInvoice": echo_invoice,
                "LLMGoodsReceipt": echo_goods_receipt,
            }[name]
            parsed = echo(truth)
        assert parsed is not None
        return completion(
            parsed.model_dump_json(),
            prompt_tokens=PROMPT_TOKENS,
            completion_tokens=COMPLETION_TOKENS,
            model=body["model"],
        )

    return reply


@pytest.fixture
def live_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name, value in {
        "LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-test-not-real",
        "OPENAI_MODEL": "primary-model",
        "LLM_INPUT_PRICE_PER_MTOK_USD": "1.00",
        "LLM_OUTPUT_PRICE_PER_MTOK_USD": "4.00",
    }.items():
        monkeypatch.setenv(name, value)


def live_report(dataset: Dataset, fake: FakeOpenAI, workdir: Path) -> EvalReport:
    harness = Harness.create("live", workdir, provider=fake.provider())
    outcomes = asyncio.run(harness.run_all(dataset.sets))
    return build_report(run_eval.meta_for(dataset, "live", harness.model_name), outcomes)


@pytest.mark.usefixtures("live_env")
def test_live_mode_with_a_perfect_model(small_dataset: Dataset, tmp_path: Path) -> None:
    fake = FakeOpenAI().script(*times(perfect_model(small_dataset.sets), 500))
    report = live_report(small_dataset, fake, tmp_path)
    assert report.meta.model == "primary-model"
    assert report.detection.overall.f1 == 1.0
    assert report.extraction.fields.value == 1.0
    perf = report.performance
    calls = len(fake.requests)
    assert calls > 3 * len(small_dataset.sets) - 2  # 3 documents a set, one set has no GRN
    assert perf.llm_calls == calls
    assert (perf.input_tokens, perf.output_tokens) == (calls * 1000, calls * 100)
    expected_cost = calls * (Decimal(1000) * 1 + Decimal(100) * 4) / 1_000_000
    assert Decimal(perf.cost_usd_total) == expected_cost.quantize(Decimal("0.0001"))
    assert "Live mode" in render(report)


@pytest.mark.usefixtures("live_env")
def test_live_mode_with_a_model_that_rejects_everything(
    small_dataset: Dataset, tmp_path: Path
) -> None:
    fake = FakeOpenAI().script(*times(error(400), 500))
    report = live_report(small_dataset, fake, tmp_path)  # finishes: no set crashes the run
    assert report.extraction.documents_extracted.num == 0
    assert report.extraction.fields.num == 0
    assert report.detection.overall.recall.value is not None
    assert report.detection.overall.recall.value < 1.0
    assert report.error_codes.get("LLM_REQUEST_REJECTED", 0) > 0
    assert report.performance.llm_calls == 0  # rejected calls are not billed
