"""Check details of the examples that running the snippets alone does not notice.

Created in December 2026, after these examples ran but gave wrong results.
"""

import ast
import json
from datetime import datetime
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import pytest
from _snippets import run_snippet
from ortools.sat.python import cp_model
from pydantic import BaseModel

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["no_overlap", "no_overlap_2d", "cumulative"])
def test_interval_examples_have_a_solution(name):
    """All four intervals can be present at once, as readers would expect."""
    namespace = run_snippet(f"advanced_modelling/{name}")
    model = namespace["model"]
    model.add(namespace["is_present_var"] == 1)
    assert cp_model.CpSolver().solve(model) == cp_model.OPTIMAL


def test_knapsack_bound_is_valid_without_a_solution():
    """Out of time, the bound must not claim 0, and must survive saving as JSON."""
    namespace = run_snippet("coding_patterns/solve_knapsack")
    instance = namespace["KnapsackInstance"](weights=[1, 2], values=[3, 4], capacity=3)
    config = namespace["KnapsackSolverConfig"](time_limit=1e-9)
    solution = namespace["solve_knapsack"](instance, config)
    assert solution.upper_bound >= 7
    saved = solution.model_dump_json()
    assert namespace["KnapsackSolution"].model_validate_json(saved) == solution


class Status(BaseModel):
    """Has the types of `TspJobStatus` that JSON does not know."""

    task_id: object
    submitted_at: datetime


def test_webhook_sends_an_object():
    """The receiver gets a JSON object, not a string that contains JSON."""
    path = ROOT / "examples/optimization_api/app/tasks.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    # Only this function: the module imports the packages of the whole service.
    function = next(n for n in tree.body if getattr(n, "name", "") == "send_webhook")
    sent = []

    def post(url, json):
        sent.append(json)
        return SimpleNamespace(raise_for_status=lambda: None)

    httpx = SimpleNamespace(post=post, HTTPStatusError=ValueError)
    namespace: dict[str, Any] = {
        "httpx": httpx,
        "TspJobRequest": None,
        "TspJobStatus": None,
    }
    exec(compile(ast.Module([function], []), str(path), "exec"), namespace)
    task_id = uuid4()
    status = Status(task_id=task_id, submitted_at=datetime(2026, 12, 23))
    namespace["send_webhook"](SimpleNamespace(webhook_url="http://test"), status)
    assert json.loads(json.dumps(sent[0]))["task_id"] == str(task_id)


@pytest.mark.parametrize("comparison", ["relative", "absolute"])
def test_performance_profile_highlights_the_best(comparison):
    """The always faster solver is drawn in bold (needs NumPy's `trapezoid`)."""
    path = ROOT / "examples/cvrp/performance_profile.py"
    data = pd.DataFrame(
        {
            "instance": ["a", "a", "b", "b"],
            "solver": ["fast", "slow", "fast", "slow"],
            "runtime": [1.0, 2.0, 1.0, 3.0],
        }
    )
    ax = run_path(str(path))["plot_performance_profile"](
        data,
        *("instance", "solver", "runtime", "min"),
        comparison=comparison,
        highlight_best=True,
    )
    try:
        widths = {line.get_label(): line.get_linewidth() for line in ax.get_lines()}
        assert widths["fast"] > widths["slow"]
    finally:
        plt.close(ax.figure)
