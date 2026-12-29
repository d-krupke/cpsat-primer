"""The examples that `widgets/example` makes runnable, created in December 2026.

`test_run_examples.py` already runs the code of all of them; this is about what
readers see and do on the pages.
"""

from contextlib import contextmanager

import pytest

LISTED = [
    ("example", "first_model", "x=0,  y=30"),
    ("advanced_modelling", "circuit", "Tour"),
    ("parameters", "assumptions", "Minimal unsat core"),
]
FOLDED = [
    ("advanced_modelling", "meetings", "meeting_a starts"),
    ("advanced_modelling", "meetings_with_rooms", "meeting_a starts"),
    ("advanced_modelling", "packing_with_rotations", "is at ("),
]
CHARTS = ["circuit", "meetings", "meetings_with_rooms", "packing_with_rotations"]
STALE = "Run the changed code to update the chart."


@contextmanager
def widget(browser, url: str, chapter: str, name: str, **options):
    """The example in view and ready; errors on the page fail the test."""
    page = browser.new_page(**options)
    page.set_default_timeout(15_000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(f"{url}/{chapter}.html")
    root = page.locator(f"[data-argument={name}]")
    # An empty part of the page has no size until its widget is loaded.
    root.evaluate("e => e.scrollIntoView({ block: 'center' })")
    root.locator(".cpsat-cell").wait_for(state="attached")
    yield root
    assert errors == []
    page.close()


def run(root) -> str:
    root.get_by_role("button", name="Run", exact=True).click()
    root.locator(".cpsat-run:not(.busy)").wait_for()
    root.get_by_text("Finished in").wait_for()
    return root.locator(".cpsat-output").inner_text()


@pytest.mark.parametrize(("chapter", "name", "expected"), LISTED)
def test_runs_below_the_python_code(browser, url, chapter, name, expected):
    """Readers see the chapter's Python code and can run it where it is."""
    with widget(browser, url, chapter, name) as root:
        python = root.locator(".listing").first
        assert "from ortools.sat.python import cp_model" in python.inner_text()
        assert expected in run(root)
        assert python.is_visible()


@pytest.mark.parametrize(("chapter", "name", "expected"), FOLDED)
def test_code_from_several_blocks_is_folded(browser, url, chapter, name, expected):
    """The chapter shows only parts of it, so the complete code can be opened."""
    with widget(browser, url, chapter, name) as root:
        assert not root.locator(".cpsat-cell").is_visible()
        root.locator("summary").click()
        assert root.get_by_label("Editable JavaScript").is_visible()
        assert not root.get_by_role("button", name="Python").is_visible()
        assert expected in run(root)


def test_change_and_reset(browser, url):
    """Changed code runs instead of the original until it is reset."""
    with widget(browser, url, "example", "first_model") as root:
        before = run(root)
        root.get_by_role("button", name="JavaScript, editable").click()
        code = root.get_by_label("Editable JavaScript")
        original = code.input_value()
        code.fill(original + '\nconsole.log("changed");\n')
        assert root.get_by_text("Run the code to see the result.").is_visible()
        assert run(root).replace("changed", "").strip() == before.strip()
        root.get_by_role("button", name="Reset").click()
        assert code.input_value() == original


def test_examples_of_a_page_are_independent(browser, url):
    """Running one must neither change nor clear another one."""
    with widget(browser, url, "advanced_modelling", "circuit") as circuit:
        output = run(circuit)
        meetings = circuit.page.locator("[data-argument=meetings]")
        meetings.evaluate("e => e.scrollIntoView({ block: 'center' })")
        meetings.locator("summary").click()
        assert "meeting_a starts" in run(meetings)
        assert circuit.locator(".cpsat-output").inner_text() == output


def test_prints_like_a_page_without_widgets(browser, url):
    """On paper there is nothing to click, only the Python code."""
    with widget(browser, url, "advanced_modelling", "circuit") as root:
        root.get_by_role("button", name="JavaScript, editable").click()
        root.page.emulate_media(media="print")
        assert root.locator(".listing").first.is_visible()
        for hidden in ("console", "hint", "tabs", "live"):
            assert not root.locator(f".cpsat-{hidden}").is_visible()
        folded = root.page.locator(".example-folded")
        assert not any(each.is_visible() for each in folded.all())


def test_fits_on_a_phone(browser, url):
    """Long lines scroll inside the code instead of widening the page."""
    size = {"width": 375, "height": 700}
    with widget(browser, url, "parameters", "assumptions", viewport=size) as root:
        run(root)
        wide = "document.documentElement.scrollWidth > innerWidth"
        assert not root.page.evaluate(wide)


@pytest.mark.parametrize("name", CHARTS)
def test_chart_is_there_before_the_first_run(browser, url, name):
    """The stored solution is shown at once, without loading the solver."""
    with widget(browser, url, "advanced_modelling", name) as root:
        assert root.locator(".example-chart svg").is_visible()
        assert root.locator("figure :is(img, .plot)").count() == 0
        loaded = "performance.getEntriesByType('resource').map((r) => r.name)"
        assert not any(".wasm" in each for each in root.page.evaluate(loaded))


def test_chart_keeps_number_and_target_of_the_figure(browser, url):
    """The text refers to the figure, whose caption still describes the chart."""
    with widget(browser, url, "advanced_modelling", "meetings") as root:
        figure = root.locator("figure#fig-meeting-schedule")
        assert figure.locator(".example-chart svg").is_visible()
        assert figure.locator("figcaption").is_visible()


def test_chart_follows_the_code(browser, url):
    """A changed example shows its own solution, but only after running it."""
    with widget(browser, url, "advanced_modelling", "circuit") as root:
        chart = root.locator(".example-chart")
        original = chart.inner_text()
        run(root)
        assert chart.inner_text() == original
        root.get_by_role("button", name="JavaScript, editable").click()
        code = root.get_by_label("Editable JavaScript")
        code.fill(code.input_value().replace("minimize", "maximize"))
        assert chart.get_by_text(STALE).is_visible()
        run(root)
        assert not chart.get_by_text(STALE).is_visible()
        assert chart.inner_text() != original
        root.get_by_role("button", name="Reset").click()
        assert chart.inner_text() == original


@pytest.mark.parametrize("name", CHARTS)
def test_chart_fits_on_a_phone(browser, url, name):
    """Charts are drawn for the width there is instead of being cut off."""
    size = {"width": 375, "height": 700}
    with widget(browser, url, "advanced_modelling", name, viewport=size) as root:
        box = root.locator(".example-chart svg").bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= size["width"]
        wide = "document.documentElement.scrollWidth > innerWidth"
        assert not root.page.evaluate(wide)


def edit_cost(root, name: str, cost: str) -> None:
    root.get_by_role("button", name=name).click()
    root.get_by_role("spinbutton", name=name).fill(cost)
    root.page.keyboard.press("Enter")


def test_costs_are_edited_in_the_graph(browser, url):
    """A new cost is written to the code, solved at once, and stays editable."""
    with widget(browser, url, "advanced_modelling", "circuit") as root:
        edit_cost(root, "Cost from 0 to 1: 13", "250")
        root.get_by_text("Finished in").wait_for(state="attached")
        assert root.get_by_role("button", name="Cost from 0 to 1: 250").is_visible()
        assert not root.get_by_text(STALE).is_visible()
        root.get_by_role("button", name="JavaScript, editable").click()
        code = root.get_by_label("Editable JavaScript").input_value()
        assert "{ from: 0, to: 1, cost: 250 }" in code
        root.get_by_role("button", name="Reset").click()
        assert root.get_by_role("button", name="Cost from 0 to 1: 13").is_visible()


def test_escape_keeps_the_cost(browser, url):
    """The keyboard is enough, and the focus returns to the label."""
    with widget(browser, url, "advanced_modelling", "circuit") as root:
        label = root.get_by_role("button", name="Cost from 0 to 1: 13")
        label.focus()
        root.page.keyboard.press("Enter")
        root.page.keyboard.type("99")
        root.page.keyboard.press("Escape")
        assert label.evaluate("e => e === document.activeElement")
        assert not root.get_by_text(STALE).is_visible()


@pytest.mark.parametrize("name", ["meetings", "meetings_with_rooms"])
def test_meetings_tell_their_times(browser, url, name):
    """Pointing at a meeting shows its name, its room if any, start and end."""
    with widget(browser, url, "advanced_modelling", name) as root:
        root.locator(".example-chart [data-tip]").first.hover()
        tip = root.page.locator(".cpsat-tip")
        assert tip.is_visible()
        text = tip.inner_text()
        assert "meeting_" in text and ":" in text
        assert ("room" in text.lower()) == (name == "meetings_with_rooms")
