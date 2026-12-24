"""The meeting schedules of the chapter on advanced modeling (December 2026).

They look like the charts on the website (`widgets/example/schedule_chart.js`)
and show the same solutions, `widgets/example/code/<name>.json`.
"""

import json

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.pyplot import subplots

from .paths import ROOT
from .style import BLUE, FULL, GREEN, INK, ORANGE, legend_above, tinted_bar

_ROOMS = (BLUE, GREEN)
_HOUR = 12  # The meetings count in steps of 5 minutes from 8:00 on.


def meetings() -> Figure:
    return _schedule("meetings", ["scheduled"])


def meetings_with_rooms() -> Figure:
    return _schedule("meetings_with_rooms", ["in room A", "in room B"])


def _schedule(name: str, labels: list[str]) -> Figure:
    path = ROOT / "widgets" / "example" / "code" / f"{name}.json"
    rooms = json.loads(path.read_text(encoding="utf-8"))["schedules"]
    tasks = [bar["task"] for bar in rooms[0]["bars"]]
    figure, ax = subplots(figsize=(FULL, 0.8 + 0.31 * len(tasks)))
    for color, room in zip(_ROOMS, rooms, strict=False):
        for row, bar in enumerate(room["bars"]):
            if bar["isPresent"]:
                box = {"left": bar["start"], "horizontal": True}
                tinted_bar(ax, row, bar["size"], 0.58, color, **box)
    for row, bar in enumerate(rooms[0]["bars"]):
        for start, end in bar["starts"]:
            ax.plot([start, end], [row, row], "o-", color=ORANGE, ms=4.5, lw=1.6)

    ax.set_yticks(range(len(tasks)), [t.removeprefix("start_") for t in tasks])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_ylim(len(tasks) - 0.5, -0.5)
    ax.grid(visible=False, axis="y")
    end = max(b["start"] + b["size"] for r in rooms for b in r["bars"])
    end = max(end, *(t for b in rooms[0]["bars"] for s in b["starts"] for t in s))
    hours = range(0, end + 1, _HOUR)
    ax.set_xticks(hours, [f"{8 + t // _HOUR}:00" for t in hours])
    ax.set_xlim(-1, end + 1)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)

    boxes = [
        Patch(fc=(color, 0.4), ec=color, label=label)
        for color, label in zip(_ROOMS, labels, strict=False)
    ]
    line = Line2D([], [], color=ORANGE, marker="o", ms=4.5, label="possible start")
    legend_above(ax, [*boxes, line])
    return figure
