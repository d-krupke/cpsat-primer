"""The example for vehicle routing in the chapter on advanced modeling.

Created in December 2026. `data/routes.json` has an instance of
`examples/cvrp/generate_instance.py` (seed 938, 32 places) and the optimal tours
of `examples/cvrp/cvrp_multi_circuit.py`.
"""

import json
from math import atan2
from typing import Any

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.pyplot import subplots

from .paths import DATA
from .style import BLUE, FULL, GREEN, INK, ORANGE, PAPER, PURPLE, SLATE, legend_above

_COLORS = (BLUE, ORANGE, PURPLE, GREEN)


def vehicle_routes() -> Figure:
    """Tours with the same color never lie next to each other."""
    data = json.loads((DATA / "routes.json").read_text(encoding="utf-8"))
    nodes = data["nodes"]
    depot = nodes[0]
    figure, ax = subplots(figsize=(FULL * 0.85, 4.6))
    for i, tour in enumerate(_by_direction(data["tours"], nodes)):
        color = _COLORS[i % len(_COLORS)]
        xs, ys, _ = zip(*(nodes[v] for v in tour), strict=True)
        ax.plot(xs, ys, color=color, lw=1.8, zorder=1)
        for v in tour[1:-1]:
            x, y, demand = nodes[v]
            ax.plot(x, y, "o", ms=12, mfc=PAPER, mec=color, mew=1.4, zorder=2)
            text: dict[str, Any] = {
                "ha": "center",
                "va": "center_baseline",
                "size": 8.5,
            }
            ax.text(x, y, str(demand), **text, color=INK, zorder=3)
    ax.plot(*depot[:2], "s", ms=12, color=INK, zorder=4)
    ax.set(aspect="equal")
    ax.set_axis_off()
    look: dict[str, Any] = {"ls": "", "ms": 10}
    legend_above(
        ax,
        [
            Line2D([], [], marker="s", color=INK, **look, label="depot"),
            Line2D(
                [],
                [],
                marker="o",
                mfc=PAPER,
                mec=SLATE,
                **look,
                label="customer with its demand",
            ),
        ],
    )
    return figure


def _by_direction(tours: list[list[int]], nodes: list[list[int]]) -> list[list[int]]:
    """Sort the tours by the direction in which they leave the depot."""

    def direction(tour: list[int]) -> float:
        stops = [nodes[v] for v in tour[1:-1]]
        x, y = (sum(s[k] - nodes[0][k] for s in stops) for k in (0, 1))
        return atan2(y, x)

    return sorted(tours, key=direction)
