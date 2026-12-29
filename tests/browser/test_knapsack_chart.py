"""Packing and moving items in the chart, see `conftest.py`. Created in December 2026."""

import pytest
from _knapsack_page import (
    example,
    solve,
    totals,
    status,
    set_number,
    code_field,
    open_code,
    open_text,
    numbers,
    dot,
    is_packed,
    readout,
    center,
    drag,
    swipe,
)

api = pytest.importorskip("playwright.sync_api")


def test_packing_by_hand(browser, url):
    """Pointer and keyboard change the same packing, with feedback on it."""
    with example(browser, url) as page:
        dot(page, 98).click()
        assert page.locator(".knapsack-coins span").count() == 1
        assert "Value 76" in totals(page)
        assert "Item 98: weight 905, value 76, packed" in readout(page)
        page.keyboard.press("Space")
        assert "0 items packed" in totals(page)
        solve(page)
        dot(page, 14).click()
        assert "57 below the best possible value of 1,161" in status(page)
        dot(page, 0).click()
        assert "Too heavy" in status(page)
        page.wait_for_function("!document.querySelector('.knapsack-coins span')")
        assert page.errors == []


def test_the_own_packing_is_not_lost(browser, url):
    """After solving, a button switches between CP-SAT's packing and one's own."""
    with example(browser, url) as page:
        swap = page.locator(".knapsack button[name=swap]")
        assert swap.is_disabled()
        dot(page, 98).click()
        solve(page)
        best = totals(page)
        assert "Value 1,161" in best
        swap.click()
        assert "Value 76" in totals(page)
        assert "1,085 below the best possible value" in status(page)
        assert swap.inner_text() == "Show CP-SAT's packing"
        swap.click()
        assert totals(page) == best
        assert "best possible value" in status(page)
        # Other items have another best packing.
        page.get_by_role("button", name="New random items").click()
        assert swap.is_disabled()


def test_enter_only_applies_a_number(browser, url):
    """Readers often want to change another number before solving."""
    with example(browser, url) as page:
        for label, number in (("Capacity", "500"), ("Items", "30")):
            field = page.get_by_label(label, exact=True)
            field.fill(number)
            field.press("Enter")
        code = code_field(page).input_value()
        assert "const capacity = 600;" in code  # random items come with their own
        field.blur()
        assert code_field(page).input_value() == code  # not random once more
        assert not any("cp_sat_runtime" in request for request in page.requests)


@pytest.mark.parametrize("width", [1280, 390])
def test_nothing_moves_while_solving(browser, url, width):
    """The log is cleared and written again above the chart."""
    watch = """() => {
      window.tops = new Set();
      const places = [".knapsack", ".knapsack-solve", ".knapsack-credit"];
      const look = () => {
        const top = (s) => document.querySelector(s).getBoundingClientRect().top;
        tops.add(places.map((s) => Math.round(top(s) + scrollY)).join());
        requestAnimationFrame(look);
      };
      look();
    }"""
    size = {"width": width, "height": 900}
    with example(browser, url, viewport=size) as page:
        solve(page)
        page.evaluate(watch)
        page.wait_for_timeout(200)
        solve(page)
        page.wait_for_timeout(200)
        assert page.evaluate("tops.size") == 1


def test_keyboard_reaches_every_item(browser, url):
    """Arrows go through the items in the order of the axes."""
    with example(browser, url) as page:
        open_text(page).fill("30,1\n10,3\n20,2")
        page.locator(".knapsack svg").focus()
        seen = []
        for key in ("Right", "Right", "Right", "Right", "Up", "Down", "Down"):
            page.keyboard.press(f"Arrow{key}")
            seen.append(readout(page)[:6])
        assert seen == [f"Item {i}" for i in (1, 2, 0, 0, 2, 0, 0)]
        page.keyboard.press("Enter")
        assert is_packed(page, 0)


def test_dragging_changes_the_item(browser, url):
    """The code gets the new numbers, and the packing by hand stays."""
    with example(browser, url) as page:
        open_text(page).fill("100,100\n20,40\n50,50")
        dot(page, 1).click()
        assert "Value 40" in totals(page)
        drag(page, 1, 60, -30)
        weight, value = numbers(page)[1]
        assert weight > 20 and value > 40
        assert f"Value {value}" in totals(page)
        assert is_packed(page, 1), "the click after dragging must not count"
        assert not any("cp_sat_runtime" in request for request in page.requests)
        code = code_field(page).input_value()
        assert f"const weights = [100, {weight}, 50];" in code
        # Nothing can leave the axes.
        x, y = center(page, 1)
        box = page.locator(".knapsack svg").bounding_box()
        drag(page, 1, box["x"] + 2 - x, box["y"] + box["height"] - 2 - y)
        assert numbers(page)[1] == (0, 0)
        assert page.errors == []


def test_dragging_solves_again(browser, url):
    """A solution on display stays one, so its reaction can be watched."""
    with example(browser, url) as page:
        open_text(page).fill("# capacity: 50\n100,100\n20,40\n50,50")
        solve(page)
        assert "Value 50" in totals(page)
        drag(page, 2, 80, 0)
        page.wait_for_function(
            "document.querySelector('.knapsack-totals').innerText.includes('Value 40')"
        )
        page.wait_for_function("!document.querySelector('.widget.solving')")
        assert "best possible value" in status(page)
        assert is_packed(page, 1) and not is_packed(page, 2)
        assert page.errors == []


def test_fingers_scroll_unless_they_rest(browser, url):
    """The chart fills a phone's screen, so swiping over it has to scroll."""
    if browser.browser_type.name != "chromium":
        pytest.skip("touches can only be sent to Chromium")
    size = {"width": 375, "height": 800}
    with example(browser, url, viewport=size, has_touch=True) as page:
        open_text(page).fill("100,100\n20,40\n50,50")
        page.locator(".knapsack svg").scroll_into_view_if_needed()
        before = numbers(page)
        for rest, scrolls in ((0, True), (400, False)):
            top = page.evaluate("scrollY")
            swipe(page, center(page, 1), rest)
            page.wait_for_timeout(300)
            assert (page.evaluate("scrollY") != top) == scrolls
            assert (numbers(page) == before) == scrolls
        assert not is_packed(page, 1)
        page.locator(".knapsack svg").scroll_into_view_if_needed()
        page.touchscreen.tap(*center(page, 1))
        api.expect(dot(page, 1)).to_have_class("packed pointed")
        assert page.errors == []


def test_no_coins_with_reduced_motion(browser, url):
    """Some readers get sick from movement and ask their browser for less."""
    with example(browser, url, reduced_motion="reduce") as page:
        dot(page, 98).click()
        assert "Value 76" in totals(page)
        assert page.locator(".knapsack-coins span").count() == 0


def test_invalid_numbers_are_not_solved(browser, url):
    """Neither the wrong number nor the previous one may be used silently."""
    with example(browser, url) as page:
        set_number(page, "Capacity", "-1")
        page.locator(".knapsack-solve").click()
        assert page.get_by_label("Capacity", exact=True).input_value() == "-1"
        assert not any("cp_sat_runtime" in request for request in page.requests)
        set_number(page, "Capacity", "0")
        solve(page)
        assert "Value 0" in totals(page)


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_fits_on_a_phone(browser, url, scheme, tmp_path):
    """Nothing is wider than the screen. The screenshot is for looking at it."""
    size = {"width": 375, "height": 800}
    with example(browser, url, viewport=size, color_scheme=scheme) as page:
        solve(page)
        open_text(page)
        page.locator(".knapsack").screenshot(path=tmp_path / "phone.png")
        assert page.evaluate("document.documentElement.scrollWidth") <= 375


def test_stays_readable_without_javascript(browser, url):
    """The static example remains the content of the page, also in print."""
    page = browser.new_page(java_script_enabled=False)
    page.goto(f"{url}/intro.html")
    assert page.locator(".knapsack").count() == 0
    assert page.get_by_text("Total packed value: 1161.0").is_visible()
    page.close()
    with example(browser, url) as page:
        open_code(page)
        page.emulate_media(media="print")
        assert not page.locator(".knapsack").is_visible()
        assert not page.locator(".cpsat-console").is_visible()
        listings = page.locator(".cpsat-cell > .listing").all()
        assert len(listings) == 2 and all(each.is_visible() for each in listings)
