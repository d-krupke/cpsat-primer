"""
Checks the example behind the logs of the chapters, and that the table of the
subsolvers in the chapter "Parameters" is what CP-SAT really runs.
Created in December 2026 with the update of the chapters to CP-SAT 9.15.
"""

import importlib.util
import re
from pathlib import Path

import ortools
import pytest
from ortools.sat.python import cp_model

ROOT = Path(__file__).resolve().parents[1]
KINDS = ["full problem", "first solution", "interleaved", "helper"]


def load_example():
    spec = importlib.util.spec_from_file_location(
        "log_example", ROOT / "examples/log_example.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def subsolvers_of_table(workers: int) -> dict[str, dict[str, str]]:
    """Add up the rows of the table; a later `fj(2)` replaces an earlier `fj`."""
    result: dict[str, dict[str, str]] = {kind: {} for kind in KINDS}
    text = (ROOT / "chapters/parameters.md").read_text()
    for row, cells in re.findall(r"^\| \*\*(\d+)\*\* \|(.*)\|$", text, re.M):
        # The single worker runs `main`, which is not a part of the portfolio.
        if 1 < int(row) <= workers:
            for kind, cell in zip(KINDS, cells.split(" | "), strict=True):
                cell = cell.split(" (instead")[0]
                for name in re.findall(r"`(.+?)`", cell):
                    result[kind][name.split("(")[0]] = name
    return result


def subsolvers_of_log(workers: int) -> dict[str, dict[str, str]]:
    example = load_example()
    lines: list[str] = []
    example.solve(example.build_model(), workers, 0.5, lines.append)
    found = re.findall(r"^\d+ (.*) subsolvers?: \[(.*)\]", "\n".join(lines), re.M)
    return {
        kind: {name.split("(")[0]: name for name in names.split(", ")}
        for kind, names in found
    }


def test_small_model_is_solved_to_optimality():
    """The chapter shows the end of this search, so it has to end."""
    example = load_example()
    lines: list[str] = []
    status = example.solve(example.build_model(12, 4), 8, 30, lines.append)
    assert status == cp_model.OPTIMAL
    assert "Presolve summary" in "\n".join(lines)


@pytest.mark.skipif(
    not ortools.__version__.startswith("9.15"), reason="the table describes 9.15"
)
@pytest.mark.parametrize("workers", [2, 8, 16, 24, 32, 64])
def test_table_matches_the_solver(workers: int):
    """The rows up to this number of workers add up to what the log lists."""
    assert subsolvers_of_table(workers) == subsolvers_of_log(workers)
