"""Items as text and from files, see `conftest.py`. Created in December 2026."""

import time

import pytest
from _knapsack_page import (
    example,
    solve,
    totals,
    set_number,
    code_field,
    open_code,
    replace,
    open_text,
    numbers,
    drag,
)

api = pytest.importorskip("playwright.sync_api")


def test_items_as_text(browser, url):
    """Typing is applied at once; mistakes are explained and change nothing."""
    with example(browser, url) as page:
        text = open_text(page)
        assert text.input_value().startswith("# capacity: 2000\nweight,value\n395,71")
        mine = "name;value;weight\nTent;40;20\nStove;30;10"
        text.fill(mine)
        assert text.input_value() == mine, "the reader's own columns stay"
        code = code_field(page).input_value()
        assert "weights = [20, 10];" in code and "capacity = 2000;" in code
        text.fill(mine.replace("30", "3.5"))
        error = page.locator(".knapsack-error")
        assert "Line 3: the value 3.5 is not a whole number" in error.inner_text()
        assert text.get_attribute("aria-invalid") == "true"
        assert code_field(page).input_value() == code
        page.get_by_text("Edit the items as text").click()
        api.expect(error).to_be_visible()  # a mistake must not be hidden
        text.fill(mine)
        assert not error.is_visible()
        assert "Value 70" in (solve(page) and totals(page))
        # Changes elsewhere appear in the text.
        set_number(page, "Capacity", "10")
        assert text.input_value() == mine
        drag(page, 0, -40, 0)
        assert text.input_value().startswith("# capacity: 10\nweight,value\n")


def test_opening_files(browser, url):
    """Any table works; other files say why not and what to do instead."""
    with example(browser, url) as page:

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
        assert "of 30" in totals(page)
        assert "Total packed value: 11" in solve(page)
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
            assert numbers(page) == [(1, 2), (3, 4)]
        assert page.errors == []


def test_dropping_files(browser, url):
    """Dropping works on the whole example instead of leaving the page."""
    with example(browser, url) as page:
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
        assert numbers(page) == [(7, 8), (9, 10)]
        assert page.evaluate("window.marked && window.prevented")
        assert page.locator(".knapsack.dropping").count() == 0


def test_no_files_while_paused(browser, url):
    """Only a part of the file could be written into such code."""
    with example(browser, url) as page:
        open_code(page)
        replace(page, "capacity = 2000", "capacity = 2 * 1000")
        code = code_field(page).input_value()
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
        assert code_field(page).input_value() == code
        assert page.get_by_text("before you can open a file").is_visible()


def test_many_items(browser, url):
    """The largest allowed instance still reacts to every change at once."""
    with example(browser, url) as page:
        lines = "\n".join(f"{1 + i * 7919 % 999},{1 + i % 97}" for i in range(5000))
        file = {"name": "many.csv", "mimeType": "text/csv", "buffer": lines.encode()}
        start = time.monotonic()
        page.locator("input[type=file]").set_input_files(file)
        api.expect(page.locator(".knapsack circle")).to_have_count(5000)
        assert time.monotonic() - start < 3
        page.get_by_role("button", name="Empty the knapsack").click()
        assert page.errors == []
