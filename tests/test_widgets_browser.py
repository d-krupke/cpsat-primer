"""Uses the knapsack example like a reader would, created in December 2026.

Optional, because it needs a browser and the finished website:

    uv run --no-sync python -m book web
    uv run --no-sync --with playwright playwright install chromium firefox
    uv run --no-sync --with playwright pytest tests/test_widgets_browser.py
"""

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from book.config import ROOT

api = pytest.importorskip("playwright.sync_api")
SITE = ROOT / "dist" / "site"
if not (SITE / "widgets" / "cpsat" / "cpsat.mjs").is_file():
    pytest.skip("needs the website with the solver", allow_module_level=True)


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture(scope="module")
def url() -> Iterator[str]:
    handler = partial(_Quiet, directory=str(SITE))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}"
        server.shutdown()


@pytest.fixture(scope="module", params=["chromium", "firefox"])
def browser(request):
    with api.sync_playwright() as playwright:
        browser = getattr(playwright, request.param).launch()
        yield browser
        browser.close()


@contextmanager
def _example(browser, url: str, **options):
    """The page with the example in view; errors on the page fail the test."""
    page = browser.new_page(**options)
    page.set_default_timeout(15_000)
    page.requests, errors = [], []
    page.on("request", lambda request: page.requests.append(request.url))
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda m: m.type == "error" and errors.append(m.text))
    page.errors = errors
    page.goto(f"{url}/intro.html")
    page.locator("[data-widget=knapsack]").scroll_into_view_if_needed()
    page.locator(".knapsack circle").first.wait_for()
    yield page
    page.close()


def _solve(page, button: int = -1) -> str:
    """Solve with the button at the chart (or 0: at the code); return the output."""
    page.locator(".knapsack-solve:visible").nth(button).click()
    page.wait_for_function("!document.querySelector('.widget.solving')")
    return page.locator(".knapsack-output").text_content()


def _totals(page) -> str:
    return page.locator(".knapsack-totals").inner_text()


def _status(page) -> str:
    return page.locator(".knapsack-status").inner_text()


def _set(page, label: str, number: str) -> None:
    field = page.get_by_label(label, exact=True)
    field.fill(number)
    field.blur()


def _code(page):
    return page.get_by_label("Editable JavaScript")


def _open_code(page):
    page.get_by_role("button", name="JavaScript, editable").click()
    return _code(page)


def _replace(page, before: str, after: str) -> None:
    code = _code(page).input_value()
    assert before in code
    _code(page).fill(code.replace(before, after))


def _open_text(page):
    page.get_by_text("Edit the items as text").click()
    return page.get_by_label("Items as text", exact=True)


def _numbers(page) -> list[tuple[int, int]]:
    """Weight and value of all items, as they are in the code."""
    code = _code(page).input_value()
    lists = [
        json.loads(code.split(f"const {name} = ")[1].split(";")[0])
        for name in ("weights", "values")
    ]
    return list(zip(*lists, strict=True))


def _dot(page, item: int):
    return page.locator(".knapsack circle").nth(item)


def _is_packed(page, item: int) -> bool:
    return "packed" in (_dot(page, item).get_attribute("class") or "")


def _readout(page) -> str:
    return page.locator(".knapsack-item").inner_text()


def _center(page, item: int) -> tuple[float, float]:
    box = _dot(page, item).bounding_box()
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def _drag(page, item: int, dx: float, dy: float) -> None:
    page.locator(".knapsack svg").scroll_into_view_if_needed()
    x, y = _center(page, item)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx, y + dy, steps=5)
    page.mouse.up()


def _swipe(page, start: tuple[float, float], rest: int) -> None:
    """Move a finger up by 90 pixels after resting for some milliseconds."""
    client = page.context.new_cdp_session(page)
    x, y = start
    touch = {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]}
    client.send("Input.dispatchTouchEvent", touch)
    page.wait_for_timeout(rest)
    for step in range(1, 10):
        points = [{"x": x, "y": y - 10 * step}]
        touch = {"type": "touchMove", "touchPoints": points}
        client.send("Input.dispatchTouchEvent", touch)
    client.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})


def test_shows_the_log_and_the_result(browser, url):
    """Same result as in the chapter; the solver is only loaded when needed."""
    with _example(browser, url) as page:
        _open_code(page)
        assert not any("cpsat_core" in request for request in page.requests)
        output = _solve(page, button=0)
        assert output.index("Starting CP-SAT") < output.index("Optimal selection: [2,")
        assert output.endswith("Total packed value: 1161\n")
        box = page.locator(".knapsack-output")
        end = "e => e.scrollHeight - e.clientHeight - e.scrollTop < 4"
        assert box.evaluate(end)
        page.get_by_role("button", name="Full log").click()
        assert box.evaluate("e => e.scrollTop") == 0
        assert "best possible value" in _status(page)
        assert "Value 1,161" in _totals(page)
        assert page.locator(".knapsack circle.packed").count() == 19
        assert all(
            request.startswith((url, f"blob:{url}")) for request in page.requests
        )
        assert page.errors == []


def test_solves_below_the_python_code(browser, url):
    """The unchanged JavaScript is the same model, so nobody has to switch."""
    with _example(browser, url) as page:
        python = page.locator(".widget > .listing").first
        assert "log_search_progress = True" in python.inner_text()
        output = page.locator(".knapsack-output")
        assert output.inner_text().startswith("[... solver log ...]")
        assert "Starting CP-SAT" in _solve(page, button=0)
        assert python.is_visible() and not _code(page).is_visible()
        # The result of changed code does not belong below the Python code.
        _open_code(page)
        _replace(page, "capacity = 2000", "capacity = 2050")
        assert "1168" in _solve(page, button=0)
        page.get_by_role("button", name="Python", exact=True).click()
        assert not output.is_visible()
        assert page.locator(".widget > .listing.output").is_visible()
        assert page.get_by_text("You have changed the JavaScript").is_visible()
        _solve(page, button=0)
        assert _code(page).is_visible()
        page.get_by_role("button", name="Python", exact=True).click()
        page.get_by_role("button", name="Reset").click()
        assert "Total packed value: 1161" in _solve(page, button=0)
        assert python.is_visible() and output.is_visible()
        assert page.errors == []


def test_changed_code_is_what_runs(browser, url):
    """The reader's own constraint counts, and nobody calls the result optimal."""
    with _example(browser, url) as page:
        _open_code(page)
        line = "model.maximize("
        _replace(page, line, f"model.add(xs[2].plus(xs[14]).le(1));\n{line}")
        _solve(page, button=0)
        assert "answer to your model: optimal" in _status(page)
        assert [_is_packed(page, i) for i in (2, 14)].count(True) == 1
        _replace(page, line, f"model.add(xs[0].ge(2));\n{line}")
        assert "There is no solution" in _solve(page, button=0)
        assert page.errors == []


def test_mistakes_in_the_code_are_shown(browser, url):
    """Readers will make them, and have to see what is wrong."""
    with _example(browser, url) as page:
        _open_code(page)
        _replace(page, "model.maximize(", "model.maximise(")
        assert "maximise is not a function" in _solve(page, button=0)
        _replace(page, "model.maximise(", "model.maximize((")
        assert "SyntaxError" in _solve(page, button=0)
        page.get_by_role("button", name="Reset").click()
        assert "1161" in _solve(page, button=0)


def test_random_items_rewrite_the_code(browser, url):
    """The code always shows what the chart shows, and keeps other changes."""
    with _example(browser, url) as page:
        _open_code(page)
        _replace(page, "// Now we solve", "// Now I solve")
        page.get_by_role("button", name="Python", exact=True).click()
        assert not _code(page).is_visible()
        button = page.get_by_role("button", name="New random items")
        button.scroll_into_view_if_needed()
        before = button.bounding_box()["y"]
        button.click()
        assert _code(page).is_visible()
        assert abs(button.bounding_box()["y"] - before) < 3
        code = _code(page).input_value()
        assert "weights = [395, 658," not in code
        assert "// Now I solve" in code
        _set(page, "Items", "3")
        _set(page, "Capacity", "77")
        assert "const capacity = 77;" in _code(page).input_value()
        _set(page, "Capacity", "0")
        _open_text(page).fill("5,20\n0,900\n7,30")
        assert "Total packed value: 900" in _solve(page)
        assert "Value 900" in _totals(page)
        assert page.errors == []


def test_code_changes_the_chart(browser, url):
    """Also the other way round, and it pauses for numbers it cannot read."""
    with _example(browser, url) as page:
        _open_code(page)
        _replace(page, "capacity = 2000", "capacity = 2050")
        assert "of 2,050" in _totals(page)
        assert "1168" in _solve(page, button=0)
        _replace(page, "capacity = 2050", "capacity = 2 * 1025")
        assert page.get_by_text("The chart is paused").is_visible()
        assert "1168" in _solve(page, button=0)
        _replace(page, "capacity = 2 * 1025", "capacity = 2000")
        assert "of 2,000" in _totals(page)


def test_typing_in_the_editor(browser, url):
    """The visible code is a second copy below the text field: both must agree."""
    with _example(browser, url) as page:
        editor = _open_code(page)
        editor.press("Control+End")
        editor.type("// <done>\n\n")
        shown = page.locator(".editor pre")
        assert shown.text_content().startswith(editor.input_value())
        sizes = "e => [e.offsetWidth, e.offsetHeight, e.scrollWidth, e.scrollHeight]"
        a, b = editor.evaluate(sizes), shown.evaluate(sizes)
        assert a[:2] == b[:2]
        assert a[2] <= a[0] and a[3] <= a[1], "text would scroll away"


def test_packing_by_hand(browser, url):
    """Pointer and keyboard change the same packing, with feedback on it."""
    with _example(browser, url) as page:
        _dot(page, 98).click()
        assert page.locator(".knapsack-coins span").count() == 1
        assert "Value 76" in _totals(page)
        assert "Item 98: weight 905, value 76, packed" in _readout(page)
        page.keyboard.press("Space")
        assert "0 items packed" in _totals(page)
        _solve(page)
        _dot(page, 14).click()
        assert "57 below the best possible value of 1,161" in _status(page)
        _dot(page, 0).click()
        assert "Too heavy" in _status(page)
        page.wait_for_function("!document.querySelector('.knapsack-coins span')")
        assert page.errors == []


def test_keyboard_reaches_every_item(browser, url):
    """Arrows go through the items in the order of the axes."""
    with _example(browser, url) as page:
        _open_text(page).fill("30,1\n10,3\n20,2")
        page.locator(".knapsack svg").focus()
        seen = []
        for key in ("Right", "Right", "Right", "Right", "Up", "Down", "Down"):
            page.keyboard.press(f"Arrow{key}")
            seen.append(_readout(page)[:6])
        assert seen == [f"Item {i}" for i in (1, 2, 0, 0, 2, 0, 0)]
        page.keyboard.press("Enter")
        assert _is_packed(page, 0)


def test_dragging_changes_the_item(browser, url):
    """The code gets the new numbers, and the packing by hand stays."""
    with _example(browser, url) as page:
        _open_text(page).fill("100,100\n20,40\n50,50")
        _dot(page, 1).click()
        assert "Value 40" in _totals(page)
        _drag(page, 1, 60, -30)
        weight, value = _numbers(page)[1]
        assert weight > 20 and value > 40
        assert f"Value {value}" in _totals(page)
        assert _is_packed(page, 1), "the click after dragging must not count"
        assert not any("cpsat_core" in request for request in page.requests)
        code = _code(page).input_value()
        assert f"const weights = [100, {weight}, 50];" in code
        # Nothing can leave the axes.
        x, y = _center(page, 1)
        box = page.locator(".knapsack svg").bounding_box()
        _drag(page, 1, box["x"] + 2 - x, box["y"] + box["height"] - 2 - y)
        assert _numbers(page)[1] == (0, 0)
        assert page.errors == []


def test_dragging_solves_again(browser, url):
    """A solution on display stays one, so its reaction can be watched."""
    with _example(browser, url) as page:
        _open_text(page).fill("# capacity: 50\n100,100\n20,40\n50,50")
        _solve(page)
        assert "Value 50" in _totals(page)
        _drag(page, 2, 80, 0)
        page.wait_for_function(
            "document.querySelector('.knapsack-totals').innerText.includes('Value 40')"
        )
        page.wait_for_function("!document.querySelector('.widget.solving')")
        assert "best possible value" in _status(page)
        assert _is_packed(page, 1) and not _is_packed(page, 2)
        assert page.errors == []


def test_fingers_scroll_unless_they_rest(browser, url):
    """The chart fills a phone's screen, so swiping over it has to scroll."""
    if browser.browser_type.name != "chromium":
        pytest.skip("touches can only be sent to Chromium")
    size = {"width": 375, "height": 800}
    with _example(browser, url, viewport=size, has_touch=True) as page:
        _open_text(page).fill("100,100\n20,40\n50,50")
        page.locator(".knapsack svg").scroll_into_view_if_needed()
        before = _numbers(page)
        for rest, scrolls in ((0, True), (400, False)):
            top = page.evaluate("scrollY")
            _swipe(page, _center(page, 1), rest)
            page.wait_for_timeout(300)
            assert (page.evaluate("scrollY") != top) == scrolls
            assert (_numbers(page) == before) == scrolls
        assert not _is_packed(page, 1)
        page.locator(".knapsack svg").scroll_into_view_if_needed()
        page.touchscreen.tap(*_center(page, 1))
        api.expect(_dot(page, 1)).to_have_class("packed pointed")
        assert page.errors == []


def test_items_as_text(browser, url):
    """Typing is applied at once; mistakes are explained and change nothing."""
    with _example(browser, url) as page:
        text = _open_text(page)
        assert text.input_value().startswith("# capacity: 2000\nweight,value\n395,71")
        mine = "name;value;weight\nTent;40;20\nStove;30;10"
        text.fill(mine)
        assert text.input_value() == mine, "the reader's own columns stay"
        code = _code(page).input_value()
        assert "weights = [20, 10];" in code and "capacity = 2000;" in code
        text.fill(mine.replace("30", "3.5"))
        error = page.locator(".knapsack-error")
        assert "Line 3: the value 3.5 is not a whole number" in error.inner_text()
        assert text.get_attribute("aria-invalid") == "true"
        assert _code(page).input_value() == code
        page.get_by_text("Edit the items as text").click()
        api.expect(error).to_be_visible()  # a mistake must not be hidden
        text.fill(mine)
        assert not error.is_visible()
        assert "Value 70" in (_solve(page) and _totals(page))
        # Changes elsewhere appear in the text.
        _set(page, "Capacity", "10")
        assert text.input_value() == mine
        _drag(page, 0, -40, 0)
        assert text.input_value().startswith("# capacity: 10\nweight,value\n")


def test_opening_files(browser, url):
    """Any table works; other files say why not and what to do instead."""
    with _example(browser, url) as page:

        def choose(name: str, content: bytes) -> None:
            with page.expect_file_chooser() as chooser:
                page.get_by_role("button", name="Open CSV file").click()
            chooser.value.set_files(
                {"name": name, "mimeType": "text/csv", "buffer": content}
            )

        choose("a.csv", b"# capacity: 30\nw,p\n10,5\n20,6\n30,7\n")
        api.expect(page.locator(".knapsack-status")).to_contain_text(
            "Opened a.csv with 3 items."
        )
        assert "of 30" in _totals(page)
        assert "Total packed value: 11" in _solve(page)
        choose("b.csv", b"1\t2\n3\t4\n")
        api.expect(page.locator(".knapsack-status")).to_contain_text(
            "does not contain a capacity, so that stays 30"
        )
        error = page.locator(".knapsack-error")
        for name, content, message in (
            ("c.csv", b"weight,value\n1,many\n", 'Line 2: the value "many"'),
            ("d.xlsx", b"PK\x03\x04\x00\xff", "save it as CSV"),
            ("e.csv", b"1,2\n" * 300_000, "larger than 1 MB"),
        ):
            choose(name, content)
            api.expect(error).to_contain_text(f"Could not use {name}.")
            assert message in error.inner_text()
            assert _numbers(page) == [(1, 2), (3, 4)]
        assert page.errors == []


def test_dropping_files(browser, url):
    """Dropping works on the whole example instead of leaving the page."""
    with _example(browser, url) as page:
        page.locator(".knapsack").evaluate(
            """form => {
              const data = new DataTransfer();
              data.items.add(new File(["7,8\\n9,10"], "mine.csv"));
              const options = {dataTransfer: data, bubbles: true, cancelable: true};
              const svg = form.querySelector("svg");
              const over = new DragEvent("dragover", options);
              svg.dispatchEvent(over);
              window.marked = form.classList.contains("dropping");
              const drop = new DragEvent("drop", options);
              svg.dispatchEvent(drop);
              window.prevented = over.defaultPrevented && drop.defaultPrevented;
            }"""
        )
        api.expect(page.locator(".knapsack circle")).to_have_count(2)
        assert _numbers(page) == [(7, 8), (9, 10)]
        assert page.evaluate("window.marked && window.prevented")
        assert page.locator(".knapsack.dropping").count() == 0


def test_no_files_while_paused(browser, url):
    """Only a part of the file could be written into such code."""
    with _example(browser, url) as page:
        _open_code(page)
        _replace(page, "capacity = 2000", "capacity = 2 * 1000")
        code = _code(page).input_value()
        accepted = page.locator(".knapsack").evaluate(
            """form => {
              const data = new DataTransfer();
              data.items.add(new File(["7,8"], "mine.csv"));
              const options = {dataTransfer: data, bubbles: true, cancelable: true};
              form.dispatchEvent(new DragEvent("dragover", options));
              const marked = form.classList.contains("dropping");
              form.dispatchEvent(new DragEvent("drop", options));
              return marked;
            }"""
        )
        page.wait_for_timeout(300)
        assert not accepted
        assert _code(page).input_value() == code
        assert page.get_by_text("before you can open a file").is_visible()


def test_stopping_without_an_answer(browser, url):
    """A time limit is something readers will try, and no mistake in the code."""
    with _example(browser, url) as page:
        _open_code(page)
        _replace(
            page,
            "await solver.solve(model);",
            "solver.parameters.maxTimeInSeconds = 0;\n"
            "console.log(await solver.solve(model)); /*",
        )
        _replace(page, "solver.objectiveValue);", "solver.objectiveValue); */")
        assert _solve(page, button=0).endswith("UNKNOWN\n")
        assert "answer to your model: unknown" in _status(page)


def test_many_items(browser, url):
    """The largest allowed instance still reacts to every change at once."""
    with _example(browser, url) as page:
        lines = "\n".join(f"{1 + i * 7919 % 999},{1 + i % 97}" for i in range(5000))
        file = {"name": "many.csv", "mimeType": "text/csv", "buffer": lines.encode()}
        start = time.monotonic()
        page.locator("input[type=file]").set_input_files(file)
        api.expect(page.locator(".knapsack circle")).to_have_count(5000)
        assert time.monotonic() - start < 3
        page.get_by_role("button", name="Empty the knapsack").click()
        assert page.errors == []


def test_no_coins_with_reduced_motion(browser, url):
    """Some readers get sick from movement and ask their browser for less."""
    with _example(browser, url, reduced_motion="reduce") as page:
        _dot(page, 98).click()
        assert "Value 76" in _totals(page)
        assert page.locator(".knapsack-coins span").count() == 0


def test_invalid_numbers_are_not_solved(browser, url):
    """Neither the wrong number nor the previous one may be used silently."""
    with _example(browser, url) as page:
        _set(page, "Capacity", "-1")
        page.locator(".knapsack-solve:visible").last.click()
        assert page.get_by_label("Capacity", exact=True).input_value() == "-1"
        assert not any("cpsat_core" in request for request in page.requests)
        _set(page, "Capacity", "0")
        _solve(page)
        assert "Value 0" in _totals(page)


def test_stop_and_solve_again(browser, url):
    """Even code that never ends can be stopped."""
    with _example(browser, url) as page:
        _open_code(page)
        _replace(page, "// Now we solve", "while (true);\n// Now we solve")
        page.locator(".knapsack-solve:visible").first.click()
        assert page.get_by_label("Capacity", exact=True).is_disabled()
        page.get_by_role("button", name="Stop").first.click()
        assert "Stopped" in _status(page)
        _replace(page, "while (true);", "")
        assert "1161" in _solve(page)


def test_failed_download_can_be_repeated(browser, url):
    """The reader learns what happened and may try again without a reload."""
    for file in ("cpsat/worker.js", "cpsat/cpsat_core.wasm"):
        with _example(browser, url) as page:
            pattern = f"**/widgets/{file}"
            page.context.route(pattern, lambda route: route.abort())
            assert "try again" in _solve(page)
            page.context.unroute(pattern)
            assert "1161" in _solve(page)


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_fits_on_a_phone(browser, url, scheme, tmp_path):
    """Nothing is wider than the screen. The screenshot is for looking at it."""
    size = {"width": 375, "height": 800}
    with _example(browser, url, viewport=size, color_scheme=scheme) as page:
        _solve(page)
        _open_text(page)
        page.locator(".knapsack").screenshot(path=tmp_path / "phone.png")
        assert page.evaluate("document.documentElement.scrollWidth") <= 375


def test_stays_readable_without_javascript(browser, url):
    """The static example remains the content of the page, also in print."""
    page = browser.new_page(java_script_enabled=False)
    page.goto(f"{url}/intro.html")
    assert page.locator(".knapsack").count() == 0
    assert page.get_by_text("Total packed value: 1161.0").is_visible()
    page.close()
    with _example(browser, url) as page:
        _open_code(page)
        page.emulate_media(media="print")
        assert not page.locator(".knapsack").is_visible()
        assert not page.locator(".knapsack-console").is_visible()
        for listing in page.locator(".widget > .listing").all():
            assert listing.is_visible()
