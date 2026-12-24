"""The kinds of callouts and how each output shows them.

Created in December 2026 for the book generator. To add a kind, add it to
`CALLOUTS`, its colour to `static/text.css`, and, unless the search core
manuscript has it, its environment to `templates/book.tex`. The tests check
that nothing is missing.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Callout:
    kind: str
    title: str  # unless the text brings its own
    markers: tuple[str, ...]  # how the chapters write it, after `> `
    icon: str  # images/<icon>_platypus.webp
    latex: str  # name of the environment, after `platypus`
    github: str = ""  # what replaces the markers in the README, if anything
    latex_title: bool = True  # whether the environment accepts a title


CALLOUTS = (
    Callout("tip", "Tip", ("[!TIP]",), "idea", "tip"),
    Callout("info", "Note", ("[!NOTE]",), "info", "info"),
    Callout("warning", "Warning", ("[!WARNING]", ":warning:"), "warning", "warning"),
    Callout("book", "Further reading", (":reference:",), "book", "book", "[!NOTE]"),
    Callout(
        "log",
        "In the solve log",
        (":log:",),
        "log",
        "log",
        "[!NOTE]",
        latex_title=False,
    ),
    Callout(
        "tune",
        "Tuning the search",
        (":tune:",),
        "tune",
        "param",
        "[!TIP]",
        latex_title=False,
    ),
    Callout("video", "Video", (":video:",), "tv", "video", "[!TIP]"),
)
BY_KIND = {callout.kind: callout for callout in CALLOUTS}
BY_MARKER = {marker: callout for callout in CALLOUTS for marker in callout.markers}
