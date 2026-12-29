"""Improves six problems by clicking on them like a reader, created in December 2026.

`widgets/neighborhoods/search.test.mjs` has the problems and their code without a
page.
"""

import re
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


@pytest.mark.parametrize("name", ["knapsack", "districts"])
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


def test_the_length_of_a_tour_changes_directly(browser, url):
    """Its bar only shows real tours, so readers see what a move has changed."""
    late = []
    width = "e => e.querySelector('.bar').getBBox().width"
    with widget(browser, url, "budget") as root:
        svg = root.locator("svg")
        before = svg.evaluate(width)
        root.page.route("**/*.wasm", late.append)
        svg.click()
        root.page.wait_for_timeout(600)
        assert svg.evaluate(width) == before
        late[0].continue_()
        wait_for_moves(root, 1)
        settle(root)
        root.page.wait_for_timeout(700)
        assert svg.evaluate(width) != before


def test_items_stay_where_they_are(browser, url):
    """Only the packing breaks. New dots would look like other items."""
    late = []
    with widget(browser, url, "knapsack") as root:
        items = root.locator("circle.dot:not(.in, .old)")
        packed = root.locator("circle.dot.in")
        assert items.count() == 80
        before = packed.count()
        root.page.route("**/*.wasm", late.append)
        root.locator("svg").click()
        root.page.wait_for_timeout(600)
        assert items.count() == 80
        assert packed.count() < before
        late[0].continue_()
        wait_for_moves(root, 1)
        settle(root)
        assert items.count() == 80
        numbers = root.locator(".nb-numbers").inner_text()
        assert re.search(r"Better than at the start\s+\+\d+\.\d %", numbers)


def test_the_target_of_districts_is_explained(browser, url):
    """Above the bars, and again where the pointer is."""
    with widget(browser, url, "districts") as root:
        assert root.get_by_text(re.compile(r"^Target \d+$")).count() == 1
        assert root.get_by_text(re.compile(r"^\d+ to \d+$")).count() == 1
        tip = root.page.locator(".cpsat-tip")
        root.locator(".bar").first.hover()
        text = r"\d+ people in this district\s+Target \d+, allowed \d+ to \d+"
        assert re.fullmatch(text, tip.inner_text())
        root.locator("svg").hover(position=middle(root))
        assert re.match(r"\d people in this area", tip.inner_text())
        root.locator(".nb-title").hover()
        assert tip.is_hidden()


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
        root.locator(".nb-code summary").click()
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
        root.locator(".nb-code summary").click()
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
        root.get_by_role("switch", checked=False).click()
        root.get_by_text("local optimum").wait_for(timeout=60_000)
        root.get_by_role("switch", checked=False).wait_for()


@pytest.mark.parametrize("key", [None, "ArrowRight"])
def test_own_moves_turn_the_switch_off(browser, url, key):
    """Clicks and keys do, and the switch then calls attention to itself."""
    with widget(browser, url, "knapsack") as root:
        switch = root.get_by_role("switch", name="Run automatically")
        switch.click()
        assert switch.get_attribute("aria-checked") == "true"
        root.get_by_text("Better!").wait_for()
        if key:
            root.locator("svg").focus()
            root.page.keyboard.press(key)
        else:
            root.locator("svg").click()
        root.get_by_role("switch", checked=False).wait_for()
        assert "interrupted" in switch.get_attribute("class")
        settle(root)
        root.page.wait_for_timeout(500)  # the reader's move may be the last one
        count = moves(root)
        root.page.wait_for_timeout(800)
        assert moves(root) == count
        # Whoever uses the switch itself knows that it changes.
        switch.click()
        switch.click()
        assert "interrupted" not in switch.get_attribute("class")


def test_pause_and_start_over(browser, url):
    """Starting over gives the same problem again, a new one is different.

    The animation of the last move must not draw into the new picture.
    """
    with widget(browser, url) as root:
        before = root.locator("svg").evaluate(KEYS)
        root.get_by_role("switch", checked=False).click()
        root.get_by_text("Better!").wait_for()
        root.get_by_role("switch", checked=True).click()
        root.get_by_role("button", name="Start over").click()
        root.page.wait_for_timeout(500)  # a late move would arrive by now
        assert moves(root) == 0
        assert root.locator("svg").evaluate(KEYS) == before
        root.get_by_role("button", name="New problem").click()
        assert root.locator("svg").evaluate(KEYS) != before


# A file for every problem, a shape in its picture, and how many of them there are
OWN = {
    "knapsack": ("capacity: 9\n3,4\n5,6\n4,1\n2,2", "circle.dot:not(.in)", 4),
    "vehicles": ("capacity: 9\n0,0,0\n300,0,4\n0,300,5\n300,300,6", "circle.dot", 3),
    "budget": ("length: 900\n0,0\n300,0\n0,300\n300,300", "circle.dot", 3),
    "triangles": ("0,0\n300,0\n0,300\n300,310\n100,120", "circle.dot", 5),
    "districts": (
        "districts: 2\n" + "\n".join(f"{i % 4},{i // 4},5" for i in range(16)),
        "circle.people",
        16,
    ),
    "roster": (
        "name,Mon,Tue,Wed,Thu,Fri,Sat,Sun\nAda,x\nBen,,x\nCleo,,,x\n"
        "early,1,1,1,1,1,1,1\nlate,1,1,1,1,1,1,1\nnight,0,0,0,0,0,0,0",
        ".cell",
        21,
    ),
}


@pytest.mark.parametrize("name", PROBLEMS)
def test_own_data(browser, url, name):
    """Opened, improved, and there again after starting over."""
    content, shape, count = OWN[name]
    with widget(browser, url, name) as root:
        assert root.locator(shape).count() != count
        file = {"name": "mine.csv", "mimeType": "", "buffer": content.encode()}
        root.locator("input[type=file]").set_input_files(file)
        root.get_by_text("Opened mine.csv.").wait_for()
        assert root.locator(shape).count() == count
        before = root.locator("svg").evaluate(KEYS)
        root.locator("svg").click()
        wait_for_moves(root, 1)
        settle(root)
        root.get_by_role("button", name="Start over").click()
        assert root.locator("svg").evaluate(KEYS) == before
        root.get_by_role("button", name="New problem").click()
        assert root.locator(shape).count() != count
        assert root.locator(".instance textarea").input_value() != content


def test_mistakes_in_own_data(browser, url):
    """They are explained, and the picture stays until they are corrected."""
    with widget(browser, url, "knapsack") as root:
        root.locator(".instance summary").click()
        text = root.get_by_label("Knapsack as text")
        original = text.input_value()
        before = root.locator("svg").evaluate(KEYS)
        text.fill("3,4\n5,six")
        assert root.get_by_text("Line 2").is_visible()
        assert root.locator("svg").evaluate(KEYS) == before
        places = """e => [...e.querySelectorAll("circle.dot:not(.in)")]
          .map(c => [c.getAttribute("cx"), c.getAttribute("cy")].join()).sort()"""
        items = root.locator("svg").evaluate(places)
        text.fill(original)
        assert root.locator(".instance-error").inner_text() == ""
        # The same items, but other ones are packed at the start.
        assert root.locator("svg").evaluate(places) == items


def test_a_dropped_file_during_a_move(browser, url):
    """It replaces the problem, and the late move does not change it."""
    drop = """(e, content) => {
      const dataTransfer = new DataTransfer();
      dataTransfer.items.add(new File([content], "mine.csv"));
      e.dispatchEvent(new DragEvent("drop", { dataTransfer, bubbles: true }));
    }"""
    with widget(browser, url, "vehicles") as root:
        root.locator("svg").click()
        root.locator("svg").evaluate(drop, OWN["vehicles"][0])
        root.get_by_text("Opened mine.csv.").wait_for()
        root.page.wait_for_timeout(500)
        assert moves(root) == 0
        assert root.locator("circle.dot").count() == 3


@pytest.mark.parametrize("media", ["print", "screen"])
def test_paper_and_phone(browser, url, media):
    """There is nothing to click on paper, and a phone needs no scrolling."""
    with widget(browser, url, viewport={"width": 375, "height": 700}) as root:
        root.page.emulate_media(media=media)
        assert root.locator("svg").is_visible() == (media == "screen")
        wide = "document.documentElement.scrollWidth > innerWidth"
        assert not root.page.evaluate(wide)
