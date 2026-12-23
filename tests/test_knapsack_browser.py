"""Optional Chromium checks against a served mdBook with access to UNPKG.

Install Playwright and its Chromium browser, build and serve the book, then run
KNAPSACK_DEMO_URL=http://127.0.0.1:8127/intro.html pytest tests/test_knapsack_browser.py
"""

import os

import pytest


@pytest.fixture
def book():
    url = os.getenv("KNAPSACK_DEMO_URL")
    if not url:
        pytest.skip("Set KNAPSACK_DEMO_URL to test the interactive example")
    api = pytest.importorskip("playwright.sync_api")
    with api.sync_playwright() as pw:
        browser = pw.chromium.launch()
        yield browser, url
        browser.close()


@pytest.fixture
def demo(book):
    browser, url = book
    page = browser.new_page()
    page.goto(url + "#packing", wait_until="domcontentloaded")
    page.get_by_role("button", name="JavaScript", exact=True).click()
    return page


@pytest.mark.parametrize("case", ["no_js", "no_css"])
def test_static_example(book, case):
    browser, url = book
    page = browser.new_page(java_script_enabled=case != "no_js")
    if case == "no_css":
        page.route("**/knapsack.css", lambda route: route.abort())
    page.goto(url, wait_until="domcontentloaded")
    assert page.locator("#knapsack").count() == 1
    assert page.locator("#knapsack button, #knapsack textarea").count() == 0
    assert (
        page.locator("pre:visible")
        .filter(has_text="Total packed value: 1161.0")
        .count()
        == 1
    )


def solve(page):
    page.locator("#packing .solver-panel .solve").click()
    page.wait_for_function(
        "document.querySelector('#packing .solver-panel .solve').textContent === 'Solve'"
    )
    return page.locator(".solver-output").inner_text()


def test_original_knapsack(demo):
    assert not demo.locator("#packing .items").is_visible()
    output_box = demo.locator(".solver-output")
    assert (
        demo.locator("#packing .solver-panel .solve").bounding_box()["y"]
        < output_box.bounding_box()["y"]
    )
    height = output_box.bounding_box()["height"]
    output = solve(demo)
    assert "Total packed value: 1161.0" in output
    assert "Solve time:" in output
    assert output.index("Starting CP-SAT") < output.index("Optimal selection:")
    assert output_box.bounding_box()["height"] == height
    assert output_box.evaluate(
        "e => e.scrollTop > 0 && e.scrollHeight - e.clientHeight - e.scrollTop < 1"
    )
    toggle = demo.locator(".log-toggle")
    toggle.evaluate("e => e.scrollIntoView({block: 'center'})")
    anchor = toggle.bounding_box()["y"]
    demo.get_by_role("button", name="Full Log").click()
    output_box.evaluate("e => Promise.all(e.getAnimations().map(a => a.finished))")
    assert output_box.bounding_box()["height"] > height
    assert abs(toggle.bounding_box()["y"] - anchor) < 2
    assert output_box.evaluate("e => e.scrollTop") == 0
    demo.get_by_role("button", name="Hide Log").click()
    output_box.evaluate("e => Promise.all(e.getAnimations().map(a => a.finished))")
    assert output_box.bounding_box()["height"] == height
    assert abs(toggle.bounding_box()["y"] - anchor) < 2
    assert output_box.evaluate("e => e.scrollTop") > 0
    assert solve(demo).count("Starting CP-SAT") == 1
    demo.locator(".playground-toggle").click()
    assert demo.locator("#packing tr.packed").count() == 19


def test_table_edits(demo):
    demo.locator(".playground-toggle").click()
    output = demo.locator(".solver-output")
    height = output.bounding_box()["height"]
    demo.get_by_role("button", name="Full Log").click()
    output.evaluate("e => Promise.all(e.getAnimations().map(a => a.finished))")
    assert output.bounding_box()["height"] > height
    assert output.inner_text().startswith("Starting CP-SAT solver")
    assert "objective: 1161" in output.inner_text()
    assert not demo.workers
    for name, value in [
        ("count", "3"),
        ("capacity", "0"),
        ("weights", "0"),
        ("values", "900"),
    ]:
        field = demo.locator(f"#packing input[name={name}]").first
        field.fill(value)
        field.press("Enter")
        assert "Select Solve" in demo.locator(".solver-output").inner_text()
    assert "Starting CP-SAT" not in output.inner_text()
    assert output.bounding_box()["height"] == height
    assert not demo.workers
    assert "Total packed value: 900.0" in solve(demo)
    assert output.bounding_box()["height"] > height
    demo.get_by_role("button", name="Hide Log").click()
    output.evaluate("e => Promise.all(e.getAnimations().map(a => a.finished))")
    editor = demo.locator(".js-editor textarea")
    assert "weights = [0, 658, 113]" in editor.input_value()
    demo.locator(".randomize").click()
    assert "Select Solve" in demo.locator(".solver-output").inner_text()
    assert demo.locator("#packing tr.packed").count() == 0
    assert demo.locator(".log-toggle").is_visible()
    assert "Total packed value: 0.0" in solve(demo)
    assert "weights = [0," not in editor.input_value()
    assert output.bounding_box()["height"] == height


def test_edited_capacity(demo):
    demo.locator(".playground-toggle").click()
    editor = demo.locator(".js-editor textarea")
    editor.fill(editor.input_value().replace("capacity = 2000", "capacity = 2050"))
    assert "Total packed value: 1168.0" in solve(demo)
    assert "1,168" in demo.locator("#packing .totals").inner_text()
    assert "2,038 / 2,050" in demo.locator("#packing .weight").inner_text()


def test_print_keeps_original_example_after_edit(demo):
    editor = demo.locator(".js-editor textarea")
    editor.fill(editor.input_value().replace("capacity = 2000", "capacity = 0"))
    assert "Total packed value: 0.0" in solve(demo)
    for expanded in (False, True):
        if expanded:
            demo.locator(".playground-toggle").click()
        demo.emulate_media(media="print")
        assert not demo.locator("#knapsack").is_visible()
        blocks = demo.locator(".knapsack-static:visible code").all_inner_texts()
        assert len(blocks) == 2
        assert "capacity = 2000" in blocks[0]
        assert "Total packed value: 1161.0" in blocks[1]
        assert "Solve time" not in blocks[1]
        demo.emulate_media(media="screen")
        assert "Total packed value: 0.0" in demo.locator(".solver-output").inner_text()


def test_manual_packing(demo):
    demo.locator("#packing .randomize").wait_for(state="hidden")
    editor = demo.locator(".js-editor textarea")
    original = editor.input_value()
    clear = demo.locator("#packing .clear")
    assert clear.text_content() == "Unpack all"
    assert clear.is_hidden()
    demo.locator(".playground-toggle").click()
    clear.click()
    row = demo.locator("#packing tbody tr").first
    row.locator("th").click()
    checkbox = row.get_by_role("checkbox")
    assert checkbox.is_checked()
    assert "Weight 395 / 2,000" in demo.locator("#packing .weight").inner_text()
    assert demo.locator("#packing .totals strong").inner_text() == "Value 71"
    checkbox.press("Space")
    assert not checkbox.is_checked()
    checkbox.click()
    assert checkbox.is_checked()
    clear.click()
    assert not checkbox.is_checked()
    assert editor.input_value() == original
    assert "1161.0" in solve(demo)
    assert demo.locator("#packing tr.packed").count() == 19
    demo.locator(".playground-toggle").click()
    demo.locator("#packing .solver-panel .solve").wait_for()
    assert clear.is_hidden()
    assert demo.locator("#packing .randomize").is_hidden()


def test_shared_solve_buttons(demo):
    demo.locator(".playground-toggle").click()
    editor = demo.locator(".js-editor textarea")
    editor.fill(editor.input_value() + "\nawait new Promise(() => {});")
    top = demo.locator("#packing .solver-panel .solve")
    bottom = demo.locator("#packing .controls .solve")
    height = demo.locator("#packing").bounding_box()["height"]
    bottom.click()
    demo.get_by_text("Solving…", exact=True).wait_for()
    assert top.inner_text() == bottom.inner_text() == "Stop"
    assert demo.locator("#packing").bounding_box()["height"] == height
    output = demo.locator(".solver-output")
    demo.wait_for_function(
        "document.querySelector('.solver-output').textContent.includes('Starting CP-SAT')"
    )
    demo.get_by_role("button", name="Full Log").click()
    output.evaluate("e => Promise.all(e.getAnimations().map(a => a.finished))")
    assert demo.locator("#packing").bounding_box()["height"] > height
    demo.get_by_role("button", name="Hide Log").click()
    output.evaluate("e => Promise.all(e.getAnimations().map(a => a.finished))")
    assert demo.locator("#packing").bounding_box()["height"] == height
    top.click()
    assert top.inner_text() == bottom.inner_text() == "Solve"


def test_scrollable_items(demo):
    demo.locator(".playground-toggle").click()
    count = demo.locator("#packing input[name=count]")
    count.fill("101")
    count.press("Enter")
    assert "Select Solve" in demo.locator("#packing .totals").inner_text()
    items = demo.locator("#packing .items")
    items.evaluate("e => e.scrollTop = e.scrollHeight")
    value = demo.get_by_label("Value of item 100", exact=True)
    value.fill("500")
    value.press("Enter")
    demo.locator(".clear").click()
    demo.get_by_label("Pack item 100", exact=True).check()
    items.evaluate("e => e.scrollTop = 0")
    demo.get_by_label("Pack item 0", exact=True).check()
    assert (
        "2 of 101 packed · Value 571" in demo.locator("#packing .totals").inner_text()
    )
    items.evaluate("e => e.scrollTop = e.scrollHeight")
    value.wait_for()
    assert demo.get_by_label("Pack item 100", exact=True).is_checked()
    assert value.input_value() == "500"


def test_computed_inputs_stay_read_only_during_manual_packing(demo):
    demo.locator(".playground-toggle").click()
    editor = demo.locator(".js-editor textarea")
    editor.fill(editor.input_value().replace("capacity = 2000", "capacity = 2 * 1000"))
    assert "Total packed value: 1161.0" in solve(demo)
    demo.locator(".clear").click()
    demo.get_by_label("Pack item 0", exact=True).check()
    assert demo.locator("#packing .randomize").is_disabled()
    assert not demo.get_by_label("Weight of item 0", exact=True).is_editable()
    assert demo.locator("#packing .totals strong").inner_text() == "Value 71"
    demo.locator(".reset").click()
    assert demo.get_by_label("Weight of item 0", exact=True).is_editable()


def test_invalid_input_does_not_solve_previous_model(demo):
    demo.locator(".playground-toggle").click()
    capacity = demo.locator("#packing input[name=capacity]")
    capacity.fill("-1")
    demo.locator(".controls .solve").click()
    assert capacity.input_value() == "-1"
    assert not demo.workers
    capacity.fill("0")
    capacity.press("Enter")
    assert "Total packed value: 0.0" in solve(demo)
