"""Scatter plots with performance zones for the chapter on benchmarking.

Created in December 2026. They show what the code in the chapter plots
(`examples/a_b_comparison/`), with one legend for all parts and the zones named
in words, because not everybody can tell green from red.
"""

import json
import re
from math import isnan
from typing import Any

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.pyplot import subplots
from matplotlib.ticker import EngFormatter

from .paths import DATA, ROOT
from .style import BLUE, FULL, GREEN, ORANGE, SLATE, legend_above

Runs = dict[str, dict[str, float]]


def tsp_models() -> Figure:
    """The table is that of the chapter, which is right above the plot."""
    text = (ROOT / "chapters" / "benchmarking.md").read_text(encoding="utf-8")
    row = r"^\| (\w+) +\| (Prototype|Baseline) +\|(.+)\|(.+)\|(.+)\|$"
    runs: dict[str, Runs] = {"Prototype": {}, "Baseline": {}}
    names = ("runtime", "objective", "lower bound")
    for instance, model, *cells in re.findall(row, text, re.MULTILINE):
        numbers = [float(cell) for cell in cells]
        runs[model][instance] = dict(zip(names, numbers, strict=True))
    figure, axes = subplots(1, 3, figsize=(FULL * 1.15, 2.75))
    lower_is_better = {"runtime": True, "objective": True, "lower bound": False}
    _compare(figure, axes, runs["Baseline"], runs["Prototype"], lower_is_better)
    return figure


def delivery_metrics() -> Figure:
    """The numbers are those that `a_b_comparison.ipynb` in the examples shows."""
    data = json.loads((DATA / "deliveries.json").read_text(encoding="utf-8"))
    metrics = {
        "mean_delivery_time_to_customer": True,
        "max_delivery_time_to_customer": True,
        "mean_tour_length_for_drivers": True,
        "max_tour_length_for_drivers": True,
        "revenue": False,
        "satisfaction_score": False,
    }
    figure, axes = subplots(2, 3, figsize=(FULL * 1.15, 4.9))
    _compare(figure, axes.flat, data["baseline"], data["prototype"], metrics)
    return figure


def _compare(
    figure: Figure, axes, old: Runs, new: Runs, metrics: dict[str, bool]
) -> None:
    for ax, (metric, lower_is_better) in zip(axes, metrics.items(), strict=True):
        points = [(old[i][metric], new[i][metric]) for i in old]
        _zones(ax, points, lower_is_better)
        ax.set_title(metric.replace("_", " "), pad=9)
    figure.supxlabel("baseline", size=10, color=SLATE)
    figure.supylabel("prototype", size=10, color=SLATE)
    dot: dict[str, Any] = {"color": BLUE, "marker": "o", "ls": "", "ms": 4.5}
    handles = [Line2D([], [], **dot, label="instance")]
    if any(isnan(run[metric]) for run in new.values() for metric in metrics):
        dot["marker"] = "s"
        handles.append(Line2D([], [], **dot, mfc="none", label="no solution found"))
    handles.append(Line2D([], [], color=SLATE, ls="--", lw=1, label="no change"))
    legend_above(figure, handles)


def _zones(ax: Axes, points: list[tuple[float, float]], lower_is_better: bool) -> None:
    known = [v for point in points for v in point if not isnan(v)]
    low, high = min(known) * 0.95, max(known) * 1.05
    worst = high if lower_is_better else low
    corners = {
        "above": ([low, low, high], [low, high, high], (0.16, 0.94, "left", "top")),
        "below": (
            [low, high, high],
            [low, low, high],
            (0.95, 0.05, "right", "bottom"),
        ),
    }
    better = "below" if lower_is_better else "above"
    for side, (xs, ys, (x, y, ha, va)) in corners.items():
        color = GREEN if side == better else ORANGE
        ax.fill(xs, ys, color=color, alpha=0.13, lw=0, zorder=0)
        word = "better" if side == better else "worse"
        place: dict[str, Any] = {"transform": ax.transAxes, "ha": ha, "va": va}
        ax.text(x, y, word, **place, color=color, weight="bold", zorder=5)
    ax.plot([low, high], [low, high], "--", color=SLATE, lw=1, zorder=1)
    for x, y in points:
        missing = isnan(x) or isnan(y)
        x, y = (worst if isnan(v) else v for v in (x, y))
        # The difference is the height above the diagonal, not the distance to it.
        color = GREEN if (y < x) == lower_is_better else ORANGE
        ax.plot([x, x], [x, y], color=color, lw=1, zorder=2)
        look: dict[str, Any] = {
            "mfc": "none" if missing else BLUE,
            "ms": 5 if missing else 3.6,
        }
        marker = "s" if missing else "o"
        ax.plot(x, y, marker, color=BLUE, **look, zorder=3, clip_on=False)
    ax.set(xlim=(low, high), ylim=(low, high), box_aspect=1)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(EngFormatter(sep=""))
    ax.locator_params(nbins=4)
    ax.grid(visible=False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
