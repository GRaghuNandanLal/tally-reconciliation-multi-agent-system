"""The README's numbers are the harness output: generated, cross-checked, never typed."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import sync_readme
from evaluation.readme import (
    END,
    LIVE,
    OFFLINE,
    SECTIONS,
    START,
    ReadmeError,
    Section,
    render_block,
    sync,
)
from evaluation.scoring import EvalReport

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
RESULTS = ROOT / "eval" / "results.json"
LIVE_RESULTS = ROOT / "eval" / "live" / "results.json"


def committed(path: Path = RESULTS) -> EvalReport:
    return EvalReport.model_validate_json(path.read_text(encoding="utf-8"))


def test_committed_readme_matches_committed_results() -> None:
    text = README.read_text(encoding="utf-8")
    assert sync(text, committed()) == text, "run: uv run python scripts/sync_readme.py"
    assert sync(text, committed(LIVE_RESULTS), LIVE) == text, "run: scripts/sync_readme.py"


@pytest.mark.parametrize("sec", SECTIONS, ids=lambda s: s.key)
def test_every_figure_in_a_readme_block_is_also_in_its_full_report(sec: Section) -> None:
    """Same formatting functions, so each ratio and latency must appear in results.md."""
    block = render_block(committed(ROOT / sec.results_dir / "results.json"), sec)
    full = (ROOT / sec.results_dir / "results.md").read_text(encoding="utf-8")
    figures = re.findall(r"\d+\.\d% \(\d+/\d+\)|\d+\.\d+ s", block)
    assert len(figures) > 15
    assert [f for f in figures if f not in full] == []


def test_readme_has_no_hand_typed_percentages_outside_the_blocks() -> None:
    outside = README.read_text(encoding="utf-8")
    for sec in SECTIONS:
        head, rest = outside.split(sec.start)
        outside = head + rest.split(sec.end)[1]
    assert re.findall(r"\d+(?:\.\d+)?% \(\d+/\d+\)|F1 [01]\.\d+", outside) == []


def test_committed_live_results_are_a_clean_live_run() -> None:
    """The live numbers are only quotable if no model call failed along the way."""
    live = committed(LIVE_RESULTS)
    assert live.meta.mode == "live"
    assert live.meta.sets_evaluated == live.meta.sets_in_dataset
    assert live.error_codes == {}
    assert "Live numbers:** every model call went to `" + live.meta.model in render_block(
        live, LIVE
    )


@pytest.mark.parametrize(("mode", "sec"), [("live", OFFLINE), ("offline", LIVE)])
def test_a_report_only_fits_the_section_for_its_mode(mode: str, sec: Section) -> None:
    report = committed()
    other = report.model_copy(update={"meta": report.meta.model_copy(update={"mode": mode})})
    with pytest.raises(ReadmeError, match="takes"):
        render_block(other, sec)


def test_offline_results_carry_the_offline_caveat() -> None:
    block = render_block(committed())
    assert "offline numbers: no language model was called" in block
    assert "Tokens per run" not in block  # meaningless offline, so not shown


def test_live_results_show_model_usage_and_drop_the_caveat() -> None:
    report = committed()
    live = report.model_copy(update={"meta": report.meta.model_copy(update={"mode": "live"})})
    block = render_block(live, LIVE)
    assert "offline numbers" not in block and "Live numbers" in block
    assert "Tokens per run (mean)" in block and "Cost per run (mean)" in block
    assert "Field accuracy |" in block  # no "(parsing only)" qualifier


@pytest.mark.parametrize("text", ["no markers", f"{START}\n{START}\n{END}", f"{START}"])
def test_markers_must_appear_exactly_once(text: str) -> None:
    with pytest.raises(ReadmeError):
        sync(text, committed())


def test_cli_check_write_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        f"# Title\n\n{LIVE.start}\nold\n{LIVE.end}\n\n{START}\nstale\n{END}\n\nafter\n",
        encoding="utf-8",
    )
    args = ["--readme", str(readme), "--results", str(RESULTS)]
    args += ["--live-results", str(LIVE_RESULTS)]

    assert sync_readme.main([*args, "--check"]) == 1
    assert "stale" in readme.read_text(encoding="utf-8")
    assert sync_readme.main(args) == 0
    assert "stale" not in readme.read_text(encoding="utf-8")
    assert "gpt-6-luna" in readme.read_text(encoding="utf-8").split(START)[0]
    assert readme.read_text(encoding="utf-8").endswith(f"{END}\n\nafter\n")
    assert sync_readme.main([*args, "--check"]) == 0

    readme.write_text("no markers", encoding="utf-8")
    assert sync_readme.main(args) == 2
    assert "marker" in capsys.readouterr().err
