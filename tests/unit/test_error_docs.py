"""docs/error-handling.md must describe every error code and class that exists."""

from __future__ import annotations

from pathlib import Path

from tally_recon.errors import AppError, ErrorCode

DOC = Path(__file__).resolve().parents[2] / "docs" / "error-handling.md"


def test_taxonomy_table_lists_every_code_and_class() -> None:
    text = DOC.read_text()
    missing_codes = [c.value for c in ErrorCode if f"`{c.value}`" not in text]
    missing_classes = [
        cls.__name__ for cls in AppError.registry().values() if f"`{cls.__name__}`" not in text
    ]
    assert missing_codes == []
    assert missing_classes == []


def test_documented_http_status_matches_code() -> None:
    rows = [line for line in DOC.read_text().splitlines() if line.startswith("| `")]
    by_code = {cls.code.value: cls for cls in AppError.registry().values()}
    checked = 0
    for row in rows:
        cells = [c.strip().strip("`") for c in row.strip("|").split("|")]
        if len(cells) >= 3 and cells[1] in by_code:
            assert int(cells[2]) == by_code[cells[1]].http_status, cells[1]
            checked += 1
    assert checked == len(ErrorCode)
