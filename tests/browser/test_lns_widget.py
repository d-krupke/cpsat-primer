"""Improves a tour by clicking on it like a reader, created in December 2026.

`widgets/lns/tour.test.mjs` has the calculations without a page.
"""

from contextlib import contextmanager
from math import cos, sin

import pytest

LINES = """svg => [...svg.querySelectorAll("line")].map(line => ["x1", "y1", "x2",
  "y2"].map(name => Number(line.getAttribute(name))))"""


@contextmanager
def tour(browser, url: str, **options):
    """The map in view and ready; errors on the page fail the test."""
    page = browser.new_page(**options)
    page.set_default_timeout(15_000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(f"{url}/lns.html")
    root = page.locator("[data-widget=lns]")
    root.evaluate("e => e.scrollIntoView({ block: 'center' })")
    root.locator("circle").first.wait_for()
    root.locator("svg").evaluate("e => e.scrollIntoView({ block: 'center' })")
    yield root
    assert errors == []
    page.close()


def number(root, name: str) -> int:
    text = root.locator(f"[data-number={name}]").inner_text()
    return int(text.replace(",", "").removesuffix(" %"))


def wait_for_moves(root, count: int) -> None:
    script = """count => Number(document.querySelector("[data-number=moves]")
      .textContent) >= count"""
    root.page.wait_for_function(script, arg=count)


def is_one_tour(root) -> bool:
    """Whether the drawn lines lead through all cities and back."""
    neighbors: dict[tuple, list[tuple]] = {}
    for x1, y1, x2, y2 in root.locator("svg").evaluate(LINES):
        neighbors.setdefault((x1, y1), []).append((x2, y2))
        neighbors.setdefault((x2, y2), []).append((x1, y1))
    start = previous = next(iter(neighbors))
    city = neighbors[start][0]
    length = 1
    while city != start:
        ends = neighbors[city]
        assert len(ends) == 2
        previous, city = city, ends[1] if ends[0] == previous else ends[0]
        length += 1
    return length == root.locator("circle").count()


def sorted_ends(line: list[float]) -> list[list[float]]:
    return sorted([line[:2], line[2:]])


def test_a_click_improves_the_tour_around_it(browser, url):
    """The new tour is again a single round trip."""
    with tour(browser, url) as root:
        before = number(root, "length")
        root.locator("svg").click(position={"x": 200, "y": 150})
        wait_for_moves(root, 1)
        assert number(root, "length") < before
        assert root.get_by_text("CP-SAT needed").is_visible()
        root.page.wait_for_function(
            "!document.querySelector('.lns :is(.old, .same, .new)')"
        )
        assert is_one_tour(root)


def test_a_click_destroys_at_once_and_rebuilds(browser, url):
    """It does not wait for the solver, which comes late here."""
    lines = "document.querySelectorAll('.lns line').length"
    late = []
    with tour(browser, url) as root:
        root.page.route("**/*.wasm", late.append)
        root.locator("svg").click(position={"x": 200, "y": 150})
        # Ten cities have lost at least one connection each.
        root.page.wait_for_function(f"{lines} <= 80 - 10")
        root.page.wait_for_function("document.querySelector('.lns .solving')")
        assert number(root, "moves") == 0
        late[0].continue_()
        root.page.wait_for_function("document.querySelector('.lns .new')")
        root.page.wait_for_function("!document.querySelector('.lns .new')")
        assert root.page.evaluate(lines) == 80
        assert is_one_tour(root)


def test_a_failed_move_restores_the_tour(browser, url):
    """The connections are already destroyed when the code turns out wrong."""
    with tour(browser, url) as root:
        before = sorted(map(sorted_ends, root.locator("svg").evaluate(LINES)))
        root.locator(".lns-code summary").click()
        root.get_by_label("Code of a move").fill("throw new Error('mine')")
        root.locator("svg").click()
        root.get_by_text("The move did not work: mine").wait_for()
        settled = "!document.querySelector('.lns :is(.old, .same, .new)')"
        root.page.wait_for_function(settled)
        after = sorted(map(sorted_ends, root.locator("svg").evaluate(LINES)))
        assert after == before


def test_many_quick_clicks(browser, url):
    """Clicks during a move or an animation neither break nor block anything."""
    with tour(browser, url) as root:
        for i in range(12):
            position = {"x": 80 + 35 * i, "y": 60 + 15 * i}
            root.locator("svg").click(position=position)
        root.page.wait_for_function(
            "!document.querySelector('.lns :is(.old, .same, .new, .solving)')"
        )
        moves = number(root, "moves")
        root.locator("svg").click(position={"x": 100, "y": 200})
        wait_for_moves(root, moves + 1)
        root.page.wait_for_function(
            "!document.querySelector('.lns :is(.old, .same, .new, .solving)')"
        )
        assert is_one_tour(root)


def test_runs_automatically_until_a_local_optimum(browser, url):
    """It ends by itself and tells why. No animations, so this is quick."""
    with tour(browser, url, reduced_motion="reduce") as root:
        root.get_by_role("switch", checked=False).click()
        root.get_by_role("switch", checked=True).wait_for()
        text = root.get_by_text("local optimum")
        text.wait_for(timeout=100_000)
        root.get_by_role("switch", checked=False).wait_for()
        assert number(root, "saved") > 75
        assert is_one_tour(root)


def test_changed_code_after_a_local_optimum(browser, url):
    """The automatic search tries again, as another move may help."""
    with tour(browser, url, reduced_motion="reduce") as root:
        root.get_by_label("Cities per move").fill("4")
        root.locator(".lns-code summary").click()
        code = root.get_by_label("Code of a move")
        original = code.input_value()
        code.fill("console.log(tour);")  # quick, but never helps
        root.get_by_role("switch", name="Run automatically").click()
        root.get_by_text("nothing shorter around any city").wait_for(timeout=60_000)
        before = number(root, "moves")
        code.fill(original)
        root.get_by_role("switch", name="Run automatically").click()
        wait_for_moves(root, before + 3)
        assert number(root, "saved") > 0


def test_pause_and_start_over(browser, url):
    """Starting over gives the same tour again, new cities do not."""
    with tour(browser, url) as root:
        lines = root.locator("svg").evaluate(LINES)
        root.get_by_role("switch", name="Run automatically").click()
        wait_for_moves(root, 2)
        root.get_by_role("button", name="Start over").click()
        root.page.wait_for_timeout(500)  # a late move would arrive by now
        assert number(root, "moves") == 0
        assert root.locator("svg").evaluate(LINES) == lines
        root.get_by_role("button", name="New cities").click()
        assert root.locator("svg").evaluate(LINES) != lines


def test_without_a_pointer(browser, url):
    """Arrow keys choose a city and space improves the tour around it."""
    with tour(browser, url) as root:
        root.locator("svg").focus()
        root.page.keyboard.press("ArrowRight")
        assert root.locator("circle.free").count() == 10
        root.get_by_label("Cities per move").fill("6")
        root.locator("svg").focus()
        root.page.keyboard.press("ArrowDown")
        assert root.locator("circle.free").count() == 6
        root.page.keyboard.press("Space")
        wait_for_moves(root, 1)


def test_changed_code(browser, url):
    """The next click uses it, and mistakes in it are explained."""
    with tour(browser, url) as root:
        root.locator(".lns-code summary").click()
        code = root.get_by_label("Code of a move")
        original = code.input_value()
        code.fill(
            original.replace("await solver", 'console.log("mine");\nawait solver')
        )
        root.locator("svg").click()
        root.locator(".lns-output").get_by_text("mine").wait_for()
        code.fill("console.log([1, 2, 3]);")
        root.locator("svg").click()
        root.get_by_text("has to be a tour").wait_for()
        root.get_by_role("button", name="Reset the code").click()
        assert code.input_value() == original
        root.locator("svg").click(position={"x": 50, "y": 50})
        wait_for_moves(root, 2)


@pytest.mark.parametrize("media", ["print", "screen"])
def test_paper_and_phone(browser, url, media):
    """There is nothing to click on paper, and a phone needs no scrolling."""
    with tour(browser, url, viewport={"width": 375, "height": 700}) as root:
        root.page.emulate_media(media=media)
        assert root.locator("svg").is_visible() == (media == "screen")
        wide = "document.documentElement.scrollWidth > innerWidth"
        assert not root.page.evaluate(wide)


def test_real_cities(browser, url):
    """The map shows Europe with real distances, and starting over keeps it."""
    with tour(browser, url) as root:
        root.get_by_role("button", name="European capitals").click()
        assert root.locator("circle").count() == 44
        assert root.get_by_text("Distances are in kilometers.").is_visible()
        root.locator("svg").click()
        wait_for_moves(root, 1)
        root.get_by_role("button", name="Start over").click()
        assert root.locator("circle").count() == 44
        assert is_one_tour(root)
        root.get_by_role("button", name="New cities").click()
        assert root.locator("circle").count() == 80


def test_own_cities(browser, url):
    """Typed or from a file; mistakes keep the last map and are explained."""
    with tour(browser, url) as root:
        root.locator(".instance summary").click()
        text = root.get_by_label("Cities as text")
        assert len(text.input_value().splitlines()) == 81
        text.fill("1,1\n5,1\n5,4\n1,4\n3,6")
        assert root.locator("circle").count() == 5
        assert root.get_by_text("multiplied by 100").is_visible()
        text.fill("1,1\n5,1\n5,four")
        assert root.get_by_text("Line 3").is_visible()
        assert root.locator("circle").count() == 5

        # Thousand cities on a circle, one of them twice.
        ring = [(500 * cos(i / 80), 500 * sin(i / 80)) for i in range(999)]
        rows = [f"{i} {x:.3f} {y:.3f}" for i, (x, y) in enumerate([ring[0], *ring])]
        header = "NAME: ring\nEDGE_WEIGHT_TYPE: EUC_2D\nNODE_COORD_SECTION\n"
        content = (header + "\n".join(rows) + "\nEOF\n").encode()
        file = {"name": "ring.tsp", "mimeType": "", "buffer": content}
        root.locator("input[type=file]").set_input_files(file)
        root.get_by_text("Opened ring.tsp with 1,000 cities.").wait_for()
        assert root.get_by_text("always went to the nearest city").is_visible()
        root.get_by_label("Cities per move").fill("20")
        root.locator("svg").click(position={"x": 200, "y": 150})
        wait_for_moves(root, 1)
        settled = "!document.querySelector('.lns :is(.old, .same, .new, .solving)')"
        root.page.wait_for_function(settled)
