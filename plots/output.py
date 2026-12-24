"""Write a figure as PNG, PDF, and SVG; created in December 2026.

The SVG is made to stand inside a web page: without its own style sheet, with
unique ids, and with the CSS variables of the website as colors.
"""

import io
import re
from pathlib import Path

from matplotlib.figure import Figure

from .style import VARIABLES


def save(figure: Figure, name: str, folder: Path) -> list[Path]:
    """The PNG is opaque: on GitHub, it must be readable in dark mode, too."""
    paths = [folder / f"{name}.{kind}" for kind in ("png", "pdf", "svg")]
    figure.savefig(paths[0], dpi=200, facecolor="white", metadata={"Software": None})
    figure.savefig(paths[1], metadata={"CreationDate": None})
    text = io.StringIO()
    figure.savefig(text, format="svg", metadata={"Date": None})
    paths[2].write_text(for_web_page(text.getvalue(), name), encoding="utf-8")
    return paths


def for_web_page(svg: str, name: str) -> str:
    """Turn matplotlib's SVG file into an element for the middle of a page."""
    svg = svg[svg.index("<svg") :]
    svg = re.sub(r"<metadata>.*?</metadata>\s*", "", svg, flags=re.DOTALL)
    svg = re.sub(r"<style.*?</style>\s*", "", svg, flags=re.DOTALL)
    svg = re.sub(r"<defs>\s*</defs>\s*", "", svg)
    svg = re.sub(r"<!--.*?-->\s*", "", svg, flags=re.DOTALL)
    svg = re.sub(r'\bid="', f'id="{name}-', svg)
    svg = re.sub(r'(href="#|url\(#)', rf"\g<1>{name}-", svg)
    # The view box keeps the proportions; the page decides about the size.
    svg = re.sub(r'(<svg[^>]*?) width="[^"]*"', r"\1", svg, count=1)
    svg = re.sub(r'(<svg[^>]*?) height="[^"]*"', r"\1", svg, count=1)
    for color, variable in VARIABLES.items():
        svg = svg.replace(color, f"var({variable}, {color})")
    return "\n".join(line.rstrip() for line in svg.splitlines()) + "\n"
