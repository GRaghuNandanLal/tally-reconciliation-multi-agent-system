"""Every error code in the taxonomy has at least one failure-mode test.

A static scan (not runtime collection) so the check holds when a subset of tests runs.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tally_recon.errors import ErrorCode

HERE = Path(__file__).parent


def covered_codes() -> set[ErrorCode]:
    covered: set[ErrorCode] = set()
    for path in HERE.glob("test_*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "covers"
                and node.args
                and isinstance(arg := node.args[0], ast.Attribute)
                and isinstance(arg.value, ast.Name)
                and arg.value.id == "ErrorCode"
            ):
                covered.add(ErrorCode[arg.attr])
    return covered


def test_every_error_code_has_a_failure_mode_test() -> None:
    missing = set(ErrorCode) - covered_codes()
    assert not missing, f"no failure-mode test covers: {sorted(c.value for c in missing)}"
