"""What a reader can do with the knapsack example and see of it.

Created in December 2026 for the tests in this folder; `page` always comes from
`example`.
"""

import json
from contextlib import contextmanager


@contextmanager
def example(browser, url: str, **options):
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


def solve(page, button: int = -1) -> str:
    """Solve with the button at the chart (or 0: at the code); return the output."""
    names = {0: ".cpsat-run", -1: ".knapsack-solve"}
    page.locator(names[button]).click()
    page.wait_for_function("!document.querySelector('.widget.solving')")
    return page.locator(".cpsat-output").text_content()


def totals(page) -> str:
    return page.locator(".knapsack-totals").inner_text()


def status(page) -> str:
    return page.locator(".knapsack-status").inner_text()


def set_number(page, label: str, number: str) -> None:
    field = page.get_by_label(label, exact=True)
    field.fill(number)
    field.blur()


def code_field(page):
    return page.get_by_label("Editable JavaScript")


def open_code(page):
    page.get_by_role("button", name="JavaScript, editable").click()
    return code_field(page)


def replace(page, before: str, after: str) -> None:
    code = code_field(page).input_value()
    assert before in code
    code_field(page).fill(code.replace(before, after))


def open_text(page):
    page.get_by_text("Edit the items as text").click()
    return page.get_by_label("Items as text", exact=True)


def numbers(page) -> list[tuple[int, int]]:
    """Weight and value of all items, as they are in the code."""
    code = code_field(page).input_value()
    lists = [
        json.loads(code.split(f"const {name} = ")[1].split(";")[0])
        for name in ("weights", "values")
    ]
    return list(zip(*lists, strict=True))


def dot(page, item: int):
    return page.locator(".knapsack circle").nth(item)


def is_packed(page, item: int) -> bool:
    return "packed" in (dot(page, item).get_attribute("class") or "")


def readout(page) -> str:
    return page.locator(".knapsack-item").inner_text()


def center(page, item: int) -> tuple[float, float]:
    box = dot(page, item).bounding_box()
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def drag(page, item: int, dx: float, dy: float) -> None:
    page.locator(".knapsack svg").scroll_into_view_if_needed()
    x, y = center(page, item)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx, y + dy, steps=5)
    page.mouse.up()


def swipe(page, start: tuple[float, float], rest: int) -> None:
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
