"""Tests for the data plots in `images/` (`plots/`), created in December 2026.

Drawing needs a typeface from TeX Live, which CI does not have. These tests
check the files that were drawn, and the numbers behind them.
"""

import json
import re

import pytest

from book.config import ROOT
from book.web_render import inline_plot
from plots.__main__ import PLOTS
from plots.output import for_web_page
from plots.paths import DATA
from plots.style import BLUE, VARIABLES

IMAGES = ROOT / "images"


def test_the_web_version_leaves_the_rest_of_the_page_alone():
    """A style sheet would apply to the whole page, and ids must be unique."""
    svg = f"""<?xml version="1.0"?><!DOCTYPE svg>
<svg width="9pt" height="8pt" viewBox="0 0 9 8"><metadata>x</metadata>
<defs><style type="text/css">*{{fill: red}}</style></defs>
<path id="a" style="fill: {BLUE}"/><use xlink:href="#a" clip-path="url(#b)"/></svg>"""
    page = for_web_page(svg, "plot")
    assert page.startswith('<svg viewBox="0 0 9 8">')
    assert "style type" not in page and "metadata" not in page
    assert 'id="plot-a"' in page and 'href="#plot-a"' in page
    assert "url(#plot-b)" in page
    assert f"var(--link, {BLUE})" in page


@pytest.mark.parametrize("name", PLOTS)
def test_every_plot_is_complete(name: str):
    """README, book, and website need a file each, and a chapter shows it."""
    for kind in ("png", "pdf", "svg"):
        assert (IMAGES / f"{name}.{kind}").is_file()
    chapters = (ROOT / "chapters").glob("*.md")
    assert any(f"images/{name}.png" in c.read_text("utf-8") for c in chapters)


@pytest.mark.parametrize("name", PLOTS)
def test_every_color_follows_the_theme(name: str):
    """A fixed color could be invisible in dark mode."""
    svg = (IMAGES / f"{name}.svg").read_text(encoding="utf-8")
    known = "|".join(f"var\\({v}, {c}\\)" for c, v in VARIABLES.items())
    assert not re.findall(r"#[0-9a-f]{6}\b", re.sub(known, "", svg))
    ids = re.findall(r'\bid="([^"]*)"', svg)
    assert len(ids) == len(set(ids)) and all(i.startswith(f"{name}-") for i in ids)


def test_the_corners_of_the_curves_are_those_of_the_code():
    text = (ROOT / "chapters" / "advanced_modelling.md").read_text(encoding="utf-8")
    curves = json.loads((DATA / "curves.json").read_text(encoding="utf-8"))
    as_json = {"(": "[", ")": "]", "_": ""}
    for name, variable in (
        ("production_example_cost_components", "costs"),
        ("production_example_selling_price", "gain"),
    ):
        for curve in curves[name]:
            found = re.search(rf"^{variable}_{curve['label']} = (.+)$", text, re.M)
            assert found
            points = re.sub(r"[(_)]", lambda match: as_json[match[0]], found[1])
            assert json.loads(points) == curve["corners"]


def test_the_routes_respect_the_capacity():
    """Everybody is visited once, and no vehicle carries more than 15."""
    data = json.loads((DATA / "routes.json").read_text(encoding="utf-8"))
    stops = [v for tour in data["tours"] for v in tour[1:-1]]
    assert sorted(stops) == list(range(1, len(data["nodes"])))
    for tour in data["tours"]:
        assert sum(data["nodes"][v][2] for v in tour) <= data["capacity"] == 15


def test_a_plot_on_the_website_has_a_description():
    html = inline_plot(IMAGES / "pwla.svg", 'Costs "f"')
    assert html.startswith('<svg class="plot" role="img" aria-label="Costs &quot;f')
    html = inline_plot(IMAGES / "pwla.svg", "./images/packing_percentage.png")
    assert 'aria-label="packing percentage"' in html
