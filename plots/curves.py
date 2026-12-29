"""Piecewise linear approximations of curves, created in December 2026.

`data/curves.json` has the points of the smooth curves, taken from the vector
graphics of the original plots, and the corners of the approximations, which
are those of the code in the chapter on advanced modeling.
"""

import json
from typing import Any

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.pyplot import subplots
from matplotlib.ticker import StrMethodFormatter

from .paths import DATA
from .style import BLUE, FULL, HALF, INK, ORANGE, PURPLE, RED, SLATE, legend_above

_THOUSANDS = StrMethodFormatter("{x:,.0f}")


def bulk_order() -> Figure:
    """The text of the chapter says that the segments are red."""
    figure, ax = subplots(figsize=(FULL * 0.8, 2.9))
    (curve,) = _curves("pwla")
    ax.plot(*zip(*curve["smooth"], strict=True), color=BLUE)
    ax.plot(*zip(*curve["corners"], strict=True), "o-", color=RED, ms=5, lw=1.4)
    _decorate(ax, "size of the bulk order x", "cost f(x)", [0, 2000])
    original = Line2D([], [], color=BLUE, label="original function")
    segments = Line2D(
        [], [], color=RED, marker="o", ms=5, lw=1.4, label="linear segments"
    )
    legend_above(ax, [original, segments])
    return figure


def component_costs() -> Figure:
    figure = _family("production_example_cost_components", "component", [0, 1500])
    figure.axes[0].set(xlabel="units bought", ylabel="total cost")
    return figure


def selling_prices() -> Figure:
    figure = _family("production_example_selling_price", "product", [0, 300])
    figure.axes[0].set(xlabel="units sold", ylabel="total selling price")
    return figure


def _family(name: str, noun: str, limits: list[int]) -> Figure:
    figure, ax = subplots(figsize=(HALF, 2.8))
    for color, curve in zip((BLUE, ORANGE, PURPLE), _curves(name), strict=False):
        ax.plot(*zip(*curve["smooth"], strict=True), color=color, lw=1.4, alpha=0.45)
        ax.plot(*zip(*curve["corners"], strict=True), "o-", color=color, ms=4, lw=1.4)
        x, y = curve["corners"][-1]
        label = f"{noun} {curve['label']}"
        place: dict[str, Any] = {
            "xytext": (8, 0),
            "textcoords": "offset points",
            "va": "center",
        }
        ax.annotate(label, (x, y), **place, color=INK, annotation_clip=False)
    _decorate(ax, "", "", limits)
    smooth = Line2D([], [], color=SLATE, lw=1.4, alpha=0.45, label="original")
    segments = Line2D(
        [], [], color=SLATE, marker="o", ms=4, lw=1.4, label="linear segments"
    )
    legend_above(ax, [smooth, segments])
    return figure


def _decorate(ax: Axes, x: str, y: str, limits: list[int]) -> None:
    ax.set(xlabel=x, ylabel=y)
    ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(0)
    ax.locator_params(nbins=6)
    ax.xaxis.set_major_formatter(_THOUSANDS)
    ax.yaxis.set_major_formatter(_THOUSANDS)
    for line in ax.lines:
        line.set_clip_on(False)
        line.set_zorder(3)


def _curves(name: str) -> list[dict]:
    return json.loads((DATA / "curves.json").read_text(encoding="utf-8"))[name]
