"""Improves six problems by clicking on them like a reader, created in December 2026.

`widgets/neighborhoods/search.test.mjs` has the problems and their code without a
page.
"""

from contextlib import contextmanager

import pytest

PROBLEMS = ["knapsack", "vehicles", "roster", "triangles", "districts", "budget"]
MOVING = ".neighborhoods :is(.old, .new, .solving)"
KEYS = """svg => svg.innerHTML.replace(/ (style|class)="[^"]*"/g, "")
  .split("><").sort().join()"""


@contextmanager
def widget(browser, url: str, name: str = "roster", **options):
    """One problem in view and ready; errors on the page fail the test."""
    page = browser.new_page(**options)
    page.set_default_timeout(15_000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(f"{url}/lns.html")
    root = page.locator(f"[data-widget=neighborhoods][data-argument={name}]")
    root.evaluate("e => e.scrollIntoView({ block: 'center' })")
    root.locator(".nb-numbers dd").first.wait_for()
    root.locator("svg").evaluate("e => e.scrollIntoView({ block: 'center' })")
    yield root
    assert errors == []
    page.close()


def moves(root) -> int:
    row = root.locator(".nb-numbers div", has_text="Moves")
    return int(row.locator("dd").inner_text())


def wait_for_moves(root, count: int) -> None:
    root.locator(".nb-numbers div").filter(has_text="Moves").locator("dd").filter(
        has_text=str(count)
    ).wait_for()


def settle(root) -> None:
    root.page.wait_for_function(f"!document.querySelector('{MOVING}')")


def middle(root) -> dict[str, float]:
    box = root.locator("svg").bounding_box()
    return {"x": box["width"] * 0.4, "y": box["height"] * 0.4}


@pytest.mark.parametrize("name", PROBLEMS)
def test_a_click_improves_every_problem(browser, url, name):
    """Nothing broken stays on the picture."""
    with widget(browser, url, name) as root:
        # In the middle, where several districts meet
        root.locator("svg").click()
        root.get_by_text("Better! CP-SAT").wait_for()
        assert moves(root) == 1
        settle(root)


@pytest.mark.parametrize("name", ["knapsack", "budget", "districts"])
def test_bars_shrink_and_grow_again(browser, url, name):
    """Destroyed parts use nothing until the solver, late here, rebuilds them."""
    # Drawn widths, not attributes: the change has to be animated by the browser.
    width = """e => [...e.querySelectorAll('.bar')]
      .reduce((sum, bar) => sum + bar.getBBox().width, 0)"""
    late = []
    with widget(browser, url, name) as root:
        svg = root.locator("svg")
        before = svg.evaluate(width)
        root.page.route("**/*.wasm", late.append)
        svg.click()
        root.page.wait_for_timeout(600)
        destroyed = svg.evaluate(width)
        assert destroyed < 0.97 * before
        late[0].continue_()
        wait_for_moves(root, 1)
        settle(root)
        root.page.wait_for_timeout(700)
        assert svg.evaluate(width) > destroyed
        assert root.locator(".less").count() == 0


def test_a_box_chooses_what_is_in_it(browser, url):
    """It is drawn while the pointer moves and gone afterwards."""
    with widget(browser, url, "knapsack") as root:
        box = root.locator("svg").bounding_box()
        mouse = root.page.mouse
        mouse.move(box["x"] + 150, box["y"] + 80)
        mouse.down()
        mouse.move(box["x"] + 350, box["y"] + 250, steps=4)
        assert root.locator(".box").count() == 1
        assert root.locator(".free").count() > 5
        mouse.up()
        wait_for_moves(root, 1)
        assert root.locator(".box").count() == 0


def test_a_failed_move_restores_the_picture(browser, url):
    """The pieces are already destroyed when the code turns out wrong."""
    with widget(browser, url) as root:
        before = root.locator("svg").evaluate(KEYS)
        root.locator("summary").click()
        code = root.get_by_label("Code of a move")
        original = code.input_value()
        for wrong, text in [
            ("throw new Error('mine')", "The move did not work: mine"),
            ("console.log([1, 2]);", "has to be a shift from 0 to 3"),
        ]:
            code.fill(wrong)
            root.locator("svg").focus()
            root.page.keyboard.press("Space")
            root.get_by_text(text).wait_for()
            root.locator("svg").evaluate("e => e.blur()")
            settle(root)
            assert root.locator("svg").evaluate(KEYS) == before
        root.get_by_role("button", name="Reset the code").click()
        assert code.input_value() == original


def test_every_problem_has_its_section(browser, url):
    """The heading above introduces it, and the widget says what to do."""
    page = browser.new_page()
    page.goto(f"{url}/lns.html")
    found = page.locator("[data-widget=neighborhoods]").evaluate_all(
        """all => all.map(e => {
          let above = e.previousElementSibling;
          while (!/^H\\d$/.test(above.tagName)) above = above.previousElementSibling;
          return [e.dataset.argument, above.id];
        })"""
    )
    assert [name for name, _ in found] == PROBLEMS
    assert len({heading for _, heading in found}) == len(PROBLEMS)
    for name in PROBLEMS:
        root = page.locator(f"[data-argument={name}]")
        root.evaluate("e => e.scrollIntoView()")
        root.locator(".nb-task", has_text="Try it: ").wait_for()
        assert root.locator(".nb-task span").inner_text()
    page.close()


def test_changed_code_is_used_by_its_problem_only(browser, url):
    """Two widgets on the page do not get in each other's way."""
    with widget(browser, url) as root:
        root.locator("summary").click()
        code = root.get_by_label("Code of a move")
        code.fill('console.log("mine");\n' + code.input_value())
        root.locator("svg").click(position=middle(root))
        root.locator(".nb-output").get_by_text("mine").wait_for()
        other = root.page.locator("[data-argument=districts]")
        other.evaluate("e => e.scrollIntoView({ block: 'center' })")
        other.locator("svg").click()
        wait_for_moves(other, 1)
        assert moves(root) == 1
        assert "mine" not in other.get_by_label("Code of a move").input_value()


def test_quick_clicks_and_a_restart_during_a_move(browser, url):
    """Neither breaks anything, and no late move changes the new start."""
    with widget(browser, url, "triangles") as root:
        for i in range(8):
            position = {"x": 80 + 40 * i, "y": 60 + 20 * i}
            root.locator("svg").click(position=position)
        root.get_by_role("button", name="Start over").click()
        root.page.wait_for_timeout(500)
        assert moves(root) == 0
        root.locator("svg").click(position=middle(root))
        wait_for_moves(root, 1)
        settle(root)


def test_without_a_pointer(browser, url):
    """Arrow keys choose a place, shown by a ring, and space improves it."""
    with widget(browser, url) as root:
        root.locator("svg").focus()
        root.page.keyboard.press("ArrowRight")
        assert root.locator(".aim").count() == 1
        assert root.locator(".cell.free").count() == 16
        before = root.locator(".aim").get_attribute("cx")
        root.page.keyboard.press("ArrowRight")
        assert root.locator(".aim").get_attribute("cx") != before
        root.page.keyboard.press("Space")
        wait_for_moves(root, 1)
        settle(root)
        assert root.locator(".cell.free").count() == 16  # ready for the next


def test_runs_automatically_until_a_local_optimum(browser, url):
    """It ends by itself and tells why. No animations, so this is quick."""
    with widget(browser, url, "knapsack", reduced_motion="reduce") as root:
        root.get_by_role("button", name="Run automatically").click()
        root.get_by_text("local optimum").wait_for(timeout=60_000)
        root.get_by_role("button", name="Run automatically").wait_for()


def test_pause_and_start_over(browser, url):
    """Starting over gives the same problem again, a new one is different.

    The animation of the last move must not draw into the new picture.
    """
    with widget(browser, url) as root:
        before = root.locator("svg").evaluate(KEYS)
        root.get_by_role("button", name="Run automatically").click()
        root.get_by_text("Better!").wait_for()
        root.get_by_role("button", name="Pause").click()
        root.get_by_role("button", name="Start over").click()
        root.page.wait_for_timeout(500)  # a late move would arrive by now
        assert moves(root) == 0
        assert root.locator("svg").evaluate(KEYS) == before
        root.get_by_role("button", name="New problem").click()
        assert root.locator("svg").evaluate(KEYS) != before


@pytest.mark.parametrize("media", ["print", "screen"])
def test_paper_and_phone(browser, url, media):
    """There is nothing to click on paper, and a phone needs no scrolling."""
    with widget(browser, url, viewport={"width": 375, "height": 700}) as root:
        root.page.emulate_media(media=media)
        assert root.locator("svg").is_visible() == (media == "screen")
        wide = "document.documentElement.scrollWidth > innerWidth"
        assert not root.page.evaluate(wide)
