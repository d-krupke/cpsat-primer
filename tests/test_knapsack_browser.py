"""Optional Chromium checks against a served mdBook with access to UNPKG.

Install Playwright and its Chromium browser, build and serve the book, then run
KNAPSACK_DEMO_URL=http://127.0.0.1:8127/intro.html pytest tests/test_knapsack_browser.py
"""

import os

import pytest


@pytest.fixture
def demo():
    url = os.getenv("KNAPSACK_DEMO_URL")
    if not url:
        pytest.skip("Set KNAPSACK_DEMO_URL to test the interactive example")
    api = pytest.importorskip("playwright.sync_api")
    with api.sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.goto(url + "#packing", wait_until="domcontentloaded")
        page.get_by_role("button", name="JavaScript", exact=True).click()
        yield page
        browser.close()


def solve(page):
    page.locator("#packing .solve").click()
    page.wait_for_function(
        "document.querySelector('#packing .solve').textContent === 'Solve'"
    )
    return page.locator(".solver-output").inner_text()


def test_original_knapsack(demo):
    output = solve(demo)
    assert "Total packed value: 1161.0" in output
    assert "Solve time:" in output
    assert demo.locator("#packing .items button[aria-pressed=true]").count() == 19


def test_edited_capacity(demo):
    editor = demo.locator(".js-editor textarea")
    editor.fill(editor.input_value().replace("capacity = 2000", "capacity = 2050"))
    assert "Total packed value: 1168.0" in solve(demo)
    assert "1,168" in demo.locator("#packing .totals").inner_text()
    assert "2,038 / 2,050" in demo.locator("#packing .weight").inner_text()


def test_print_keeps_original_example_after_edit(demo):
    editor = demo.locator(".js-editor textarea")
    editor.fill(editor.input_value().replace("capacity = 2000", "capacity = 0"))
    assert "Total packed value: 0.0" in solve(demo)
    for expanded in (True, False):
        if not expanded:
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
