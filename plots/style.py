"""The look of all plots, created in December 2026.

The colors are those of the website's light theme (`book/static/base.css`). In
an SVG they become the website's CSS variables, hence a plot must only use
colors from this file; use `alpha` for tints.
"""

import subprocess
from functools import cache
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.style
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure

INK = "#1b1b1d"
SLATE = "#3f4a52"
LINE = "#ccd7de"
PAPER = "#fdfdfd"
BLUE = "#24597a"
ORANGE = "#b05a00"
PURPLE = "#7a3fa0"
GREEN = "#33803a"
RED = "#b3261e"

#: The CSS variable of each color.
VARIABLES = {
    INK: "--ink",
    SLATE: "--slate",
    LINE: "--line",
    PAPER: "--paper",
    BLUE: "--link",
    ORANGE: "--warning",
    PURPLE: "--book",
    GREEN: "--tip",
    RED: "--red",
}

FULL = 6.0
"""Width in inches of a plot that uses the whole column."""
HALF = 3.6
"""Width in inches of a plot next to another one."""

_SETTINGS: dict[str, Any] = {
    "font.family": "Libertinus Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": SLATE,
    "axes.edgecolor": LINE,
    "axes.facecolor": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.titlesize": 10.5,
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": LINE,
    "grid.linewidth": 0.7,
    "xtick.color": LINE,
    "xtick.labelcolor": SLATE,
    "ytick.color": LINE,
    "ytick.labelcolor": SLATE,
    "ytick.major.size": 0,
    "lines.linewidth": 1.8,
    "legend.frameon": False,
    "figure.facecolor": "none",
    "figure.constrained_layout.use": True,
    "svg.fonttype": "none",
    "svg.hashsalt": "cpsat-primer",
    "pdf.fonttype": 3,  # an OpenType font as type 42 makes PDF readers complain
}


@cache
def use_style() -> None:
    """Load the book's typeface, which comes with TeX Live, and the settings."""
    for weight in ("Regular", "Bold"):
        command = ["kpsewhich", f"LibertinusSans-{weight}.otf"]
        found = subprocess.run(command, capture_output=True, text=True, check=False)
        if not Path(found.stdout.strip()).is_file():
            raise FileNotFoundError("The plots need Libertinus Sans from TeX Live.")
        font_manager.fontManager.addfont(found.stdout.strip())
    mpl.use("agg")
    mpl.style.use(_SETTINGS)


def tinted_bar(
    ax: Axes, at, size, width: float, color: str, *, horizontal=False, left=0
) -> None:
    """Bars like on the website: a tint of the color that hides the grid."""
    layers: tuple[dict[str, Any], ...] = (
        {"fc": PAPER, "lw": 0},
        {"fc": (color, 0.4), "ec": color, "lw": 1},
    )
    for look in layers:
        if horizontal:
            ax.barh(at, size, width, left=left, **look)
        else:
            ax.bar(at, size, width, **look)


def legend_above(target: Figure | Axes, handles: list, columns: int = 4) -> None:
    """A legend in one row above the plot, where it cannot hide any data."""
    if isinstance(target, Figure):
        target.legend(handles=handles, loc="outside upper center", ncols=columns)
    else:
        target.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncols=columns,
            columnspacing=1.4,
            handletextpad=0.6,
        )
