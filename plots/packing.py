"""Plots on packing rectangles (December 2026).

The numbers are those of the evaluation in `evaluations/packing/`; its archive
of results is read directly, without AlgBench.
"""

import json
import re
from collections import defaultdict
from statistics import mean
from zipfile import ZipFile

from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.pyplot import subplots

from .paths import ROOT
from .style import BLUE, FULL, INK, ORANGE, legend_above, tinted_bar

_FOLDER = ROOT / "evaluations" / "packing"
_DENSE = "hopper/TN5e.json"
_MODES = {"Without": BLUE, "With": ORANGE}


def solved_instances() -> Figure:
    groups = defaultdict(list)
    for mode, instance, result in _results("RectanglePacking"):
        solved = result["feasible"] or result["infeasible"]
        groups[len(_rectangles(instance)), mode].append(100 * solved)
    return _bars(groups, "instances solved")


def packed_rectangles() -> Figure:
    groups = defaultdict(list)
    for mode, instance, result in _results("RectangleKnapsack"):
        share = 100 * result["objective_value"] / result["upper_bound"]
        groups[len(_rectangles(instance)), mode].append(share)
    return _bars(groups, "rectangles packed")


def dense_packing() -> Figure:
    (placed,) = (
        re.findall(r"x=(\d+), y=(\d+)", result["solution"])
        for mode, instance, result in _results("RectanglePacking")
        if instance == _DENSE and mode == "Without"
    )
    figure, ax = subplots(figsize=(3.6, 3.6))
    for (x, y), box in zip(placed, _rectangles(_DENSE), strict=True):
        place = ((int(x), int(y)), box["width"], box["height"])
        ax.add_patch(Rectangle(*place, fc=(BLUE, 0.28), ec=BLUE, lw=0.8))
    ax.set(xlim=(-1, 201), ylim=(-1, 201), aspect="equal")
    ax.set_axis_off()
    return figure


def _bars(groups: dict[tuple[int, str], list[float]], what: str) -> Figure:
    """The mean of every group, with its number above the bar."""
    sizes = sorted({size for size, _ in groups})
    figure, ax = subplots(figsize=(FULL, 2.5))
    for shift, (mode, color) in zip((-0.2, 0.2), _MODES.items(), strict=True):
        values = [mean(groups[size, mode]) for size in sizes]
        places = [i + shift for i in range(len(sizes))]
        tinted_bar(ax, places, values, 0.34, color)
        for x, value in zip(places, values, strict=True):
            ax.text(x, value + 1.5, f"{value:.0f}", ha="center", size=8, color=INK)
    ax.set_xticks(range(len(sizes)), [str(size) for size in sizes])
    ax.set_xlabel("number of rectangles in the instance")
    ax.set_yticks(range(0, 101, 25), [f"{p} %" for p in range(0, 101, 25)])
    ax.set_ylabel(what)
    ax.set_ylim(0, 104)
    ax.grid(visible=False, axis="x")
    ax.tick_params(axis="x", length=0)
    labels = ("without rotations", "with rotations")
    legend_above(
        ax,
        [
            Patch(fc=(color, 0.4), ec=color, label=label)
            for color, label in zip(_MODES.values(), labels, strict=True)
        ],
    )
    return figure


def _results(problem: str) -> list[tuple[str, str, dict]]:
    """Mode, instance, and result of each run of a model for this problem."""
    path = _FOLDER / "PRIVATE_DATA" / "results" / "results" / "_compressed.zip"
    found = []
    with ZipFile(path) as archive:
        for name in archive.namelist():
            for line in archive.read(name).decode().splitlines():
                entry = json.loads(line)
                run = entry["parameters"]
                match = re.fullmatch(rf"run_{problem}(\w+)RotationsModel", run["func"])
                if match:
                    instance = run["args"]["instance_name"]
                    found.append((match[1], instance, entry["result"]))
    return found


def _rectangles(instance: str) -> list[dict]:
    path = _FOLDER / "instances" / instance
    return json.loads(path.read_text(encoding="utf-8"))["rectangles"]
