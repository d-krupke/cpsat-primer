"""Opening the explanations in code, see `conftest.py`. Created in December 2026."""

import pytest
from _knapsack_page import example, solve


def _note(page, text: str):
    return page.locator(".knapsack-cell .note", has_text=text).first


def test_pointing_at_code_explains_it(browser, url):
    """The text stays inside the window and leaves with the pointer."""
    with example(browser, url) as page:
        popup = page.locator(".note-popup")
        assert not popup.is_visible()
        _note(page, "accumulated_weight <= capacity").hover()
        popup.wait_for()
        code, text = popup.inner_text().split("\n", 1)
        assert code == "accumulated_weight <= capacity"
        assert "Python compares nothing here" in text
        box, size = popup.bounding_box(), page.viewport_size
        assert box["x"] >= 0 and box["x"] + box["width"] <= size["width"]
        assert box["y"] >= 0 and box["y"] + box["height"] <= size["height"]
        page.locator(".knapsack-title").hover()
        popup.wait_for(state="hidden")


def test_keyboard_opens_and_closes(browser, url):
    """Focus is enough to read a text, also for screen readers."""
    with example(browser, url) as page:
        note = _note(page, "new_bool_var")
        note.focus()
        popup = page.locator(".note-popup")
        assert "either 0 or 1" in popup.inner_text()
        assert note.get_attribute("aria-describedby") == popup.get_attribute("id")
        page.keyboard.press("Escape")
        assert not popup.is_visible()


def test_tapping_opens_and_closes(browser, url):
    """There is no pointing on a phone."""
    if browser.browser_type.name == "firefox":
        pytest.skip("Playwright has no touch in Firefox on phones")
    phone = {"width": 375, "height": 700}
    with example(browser, url, viewport=phone, has_touch=True) as page:
        popup = page.locator(".note-popup")
        _note(page, "CpModel").tap()
        popup.wait_for()
        assert popup.bounding_box()["width"] <= 375
        page.locator(".knapsack-title").tap()
        popup.wait_for(state="hidden")


def test_notes_do_not_disturb_the_example(browser, url):
    """The same code is copied and run as without them."""
    with example(browser, url) as page:
        code = page.locator(".knapsack-cell pre").first.inner_text()
        assert "model.add(accumulated_weight <= capacity)" in code
        assert "#:" not in code and "compares" not in code
        assert solve(page, button=0).endswith("Total packed value: 1161\n")


def test_readable_without_javascript(browser, url):
    """Nothing may look as if it opened, because it does not."""
    page = browser.new_page(java_script_enabled=False)
    page.goto(f"{url}/intro.html")
    note = page.locator(".note").first
    background = note.evaluate("e => getComputedStyle(e).backgroundColor")
    assert background == "rgba(0, 0, 0, 0)"
    assert not page.locator(".note-texts").first.is_visible()
    page.close()
