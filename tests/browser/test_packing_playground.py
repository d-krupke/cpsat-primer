"""Packing rectangles by hand, created in December 2026.

`packing_playground.test.mjs` covers the rules; this is about using the page.
"""

import re
from contextlib import contextmanager

import pytest
from test_example_widget import widget

NAME = "packing_with_rotations"
STATUS = ".packing-status"


@contextmanager
def playground(browser, url, preset=None, **options):
    with widget(browser, url, "advanced_modelling", NAME, **options) as root:
        if preset:
            root.locator("[name=preset]").select_option(preset)
        yield root


def piece(root, i: int):
    return root.locator(f'[data-item="{i}"]')


def label(root, i: int) -> str:
    return piece(root, i).get_attribute("aria-label")


def drag(root, i: int, x: float, y: float) -> None:
    """Move the lower left corner of a rectangle to (x, y) in the container."""
    page = root.page
    root.locator(".packing svg").scroll_into_view_if_needed()
    for part in (piece(root, i), root.locator(".packing .container")):
        part.evaluate("e => Promise.all(e.getAnimations().map((a) => a.finished))")
    box = piece(root, i).bounding_box()
    container = root.locator(".packing .container").bounding_box()
    cell = container["width"] / root.locator("[name=width]").evaluate("e => +e.value")
    left = container["x"] + x * cell
    top = container["y"] + container["height"] - y * cell - box["height"]
    page.mouse.move(box["x"] + 9, box["y"] + 9)
    page.mouse.down()
    page.mouse.move(left + 40, top + 40, steps=3)
    page.mouse.move(left + 9, top + 9, steps=3)
    page.mouse.up()


def code_of(root) -> str:
    details = root.locator("details")
    if details.get_attribute("open") is None:
        details.locator("summary").click()
    return root.get_by_label("Editable JavaScript").input_value()


def solve(root) -> None:
    root.get_by_role("button", name="Solve with CP-SAT").click()
    root.get_by_text("This is CP-SAT's packing.").wait_for()


def test_starts_with_a_puzzle(browser, url):
    """There is something to do at once, and the code has the same rectangles."""
    with playground(browser, url) as root:
        assert root.locator(STATUS).inner_text() == "0 of 12 rectangles are packed."
        assert root.locator("[name=preset]").input_value() == "cut"
        assert code_of(root).count("value: 1 }") == 12
        solve(root)
        assert "12 of 12" in root.locator(STATUS).inner_text()


def test_packing_by_hand_and_back(browser, url):
    """Dragging snaps to whole numbers; CP-SAT's packing can be left again."""
    with playground(browser, url, "text") as root:
        assert "not packed" in label(root, 1)
        drag(root, 1, 5, 4)
        assert label(root, 1) == "Rectangle 1, 4 by 5, at (5, 4)"
        solve(root)
        assert "2 of 2" in root.locator(STATUS).inner_text()
        root.get_by_role("button", name="Back to my packing").click()
        assert "at (5, 4)" in label(root, 1)
        assert "better packing" in root.locator(STATUS).inner_text()
        root.get_by_role("button", name="Show CP-SAT's packing").click()
        assert "2 of 2" in root.locator(STATUS).inner_text()


def test_click_rotates_and_dragging_out_unpacks(browser, url):
    """The click after dragging must not rotate as well."""
    with playground(browser, url, "text") as root:
        piece(root, 1).click()
        assert "5 by 4" in label(root, 1)
        drag(root, 1, 16, 5)
        assert label(root, 1) == "Rectangle 1, 4 by 5, not packed"
        root.get_by_label("Allow rotations").uncheck()
        piece(root, 1).click()
        assert "4 by 5" in label(root, 1)
        assert "not allowed" in root.locator(STATUS).inner_text()


def test_overlaps_are_shown(browser, url):
    """Overlapping rectangles are named, not only colored."""
    with playground(browser, url, "text") as root:
        drag(root, 0, 0, 0)
        drag(root, 1, 0, 0)
        assert "Some overlap: 0, 1." in root.locator(STATUS).inner_text()
        assert root.locator(".piece.overlaps").count() == 2


def test_keyboard_is_enough(browser, url):
    """Arrows pack and move, space rotates, Delete unpacks; the focus stays."""
    with playground(browser, url, "text") as root:
        piece(root, 0).focus()
        press = root.page.keyboard.press
        press("ArrowUp")
        assert "at (0, 0)" in label(root, 0)
        press("ArrowRight")
        press("Space")
        assert label(root, 0) == "Rectangle 0, 3 by 2, at (1, 0)"
        press("Delete")
        assert "not packed" in label(root, 0)
        assert piece(root, 0).evaluate("e => e === document.activeElement")


def test_changes_are_written_to_the_code(browser, url):
    """The code is what gets solved, so everything has to arrive there."""
    with playground(browser, url) as root:
        root.locator("[name=preset]").select_option("many")
        root.locator("[name=width]").fill("12")
        root.locator("[name=width]").press("Enter")
        root.get_by_label("Allow rotations").uncheck()
        code = code_of(root)
        assert code.count("{ width: 3, height: 4, value: 1 }") == 9
        assert "const container = { width: 12, height: 10 };" in code
        assert "rotated.forEach((x) => model.add(x.eq(0)));" in code
        solve(root)
        assert "8 of 9" in root.locator(STATUS).inner_text()
        root.get_by_role("button", name="Reset").click()
        assert root.locator("[name=preset]").input_value() == "cut"


def test_random_rectangles(browser, url):
    """They replace the old ones in chart and code, and start unpacked."""
    with playground(browser, url) as root:
        root.get_by_role("button", name="New random rectangles").click()
        found = re.match(r"0 of (\d+) ", root.locator(STATUS).inner_text())
        assert found and int(found[1]) >= 4
        assert code_of(root).count("value: 1 }") == int(found[1])
        assert not root.locator("[name=preset]").input_value()


def test_other_code_still_shows_its_solution(browser, url):
    """Without readable rectangles, there is nothing to pack but a result."""
    with playground(browser, url, "text") as root:
        code = code_of(root).replace("width: 2,", "width: 1 + 1,")
        root.get_by_label("Editable JavaScript").fill(code)
        assert "Run the changed code" in root.locator(STATUS).inner_text()
        assert root.locator("[name=random]").is_disabled()
        root.get_by_role("button", name="Solve with CP-SAT").click()
        root.get_by_text("2 of 2 rectangles are packed. Finished in").wait_for()
        root.get_by_role("button", name="Reset").click()
        assert root.locator("[name=random]").is_enabled()


def test_log_is_shown_live(browser, url):
    """Packing can be slow, so readers see CP-SAT working before it is done."""
    with playground(browser, url) as root:
        log = root.get_by_label("Log of CP-SAT")
        assert not log.is_visible()
        root.locator("[name=preset]").select_option("many")
        # Nine of them nearly fill it, so proving that takes some seconds.
        root.locator("[name=width]").fill("11")
        root.locator("[name=width]").press("Enter")
        root.get_by_role("button", name="Solve with CP-SAT").click()
        log.get_by_text("Starting CP-SAT solver").wait_for()
        assert root.get_by_role("button", name="Stop").is_visible()
        root.get_by_role("button", name="Stop").click()
        root.get_by_text("Stopped.").first.wait_for()
        assert "Starting CP-SAT solver" in log.inner_text()
        root.get_by_role("button", name="New random rectangles").click()
        assert not log.is_visible()


@pytest.mark.parametrize("width", [320, 390])
def test_fits_on_a_phone(browser, url, width):
    """Unpacked rectangles are below the container instead of next to it."""
    size = {"width": width, "height": 800}
    with playground(browser, url, viewport=size) as root:
        root.locator("[name=preset]").select_option("cut")
        wide = "document.documentElement.scrollWidth > innerWidth"
        assert not root.page.evaluate(wide)
        container = root.locator(".packing .container").bounding_box()
        assert piece(root, 0).bounding_box()["y"] > container["y"] + container["height"]
