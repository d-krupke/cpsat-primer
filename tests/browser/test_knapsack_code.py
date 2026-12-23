"""Solving and changing the code, see `conftest.py`. Created in December 2026."""

from _knapsack_page import (
    example,
    solve,
    totals,
    status,
    set_number,
    code_field,
    open_code,
    replace,
    open_text,
    is_packed,
)


def test_shows_the_log_and_the_result(browser, url):
    """Same result as in the chapter; the solver is only loaded when needed."""
    with example(browser, url) as page:
        open_code(page)
        assert not any("cpsat_core" in request for request in page.requests)
        output = solve(page, button=0)
        assert output.index("Starting CP-SAT") < output.index("Optimal selection: [2,")
        assert output.endswith("Total packed value: 1161\n")
        box = page.locator(".knapsack-output")
        end = "e => e.scrollHeight - e.clientHeight - e.scrollTop < 4"
        assert box.evaluate(end)
        page.get_by_role("button", name="Full log").click()
        assert box.evaluate("e => e.scrollTop") == 0
        assert "best possible value" in status(page)
        assert "Value 1,161" in totals(page)
        assert page.locator(".knapsack circle.packed").count() == 19
        assert all(
            request.startswith((url, f"blob:{url}")) for request in page.requests
        )
        assert page.errors == []


def test_solves_below_the_python_code(browser, url):
    """The unchanged JavaScript is the same model, so nobody has to switch."""
    with example(browser, url) as page:
        python = page.locator(".knapsack-cell > .listing").first
        assert "log_search_progress = True" in python.inner_text()
        output = page.locator(".knapsack-output")
        assert output.inner_text().startswith("[... solver log ...]")
        assert "Starting CP-SAT" in solve(page, button=0)
        assert python.is_visible() and not code_field(page).is_visible()
        # The result of changed code does not belong below the Python code.
        open_code(page)
        replace(page, "capacity = 2000", "capacity = 2050")
        assert "1168" in solve(page, button=0)
        page.get_by_role("button", name="Python", exact=True).click()
        assert not output.is_visible()
        assert page.locator(".knapsack-cell > .listing.output").is_visible()
        assert page.get_by_text("You have changed the JavaScript").is_visible()
        solve(page, button=0)
        assert code_field(page).is_visible()
        page.get_by_role("button", name="Python", exact=True).click()
        page.get_by_role("button", name="Reset").click()
        assert "Total packed value: 1161" in solve(page, button=0)
        assert python.is_visible() and output.is_visible()
        assert page.errors == []


def test_code_and_output_belong_together(browser, url):
    """Code, Run, and output touch each other like in a notebook, in both
    languages; how it works is only a note below them."""
    with example(browser, url) as page:
        for code in (".knapsack-cell > .listing:visible", ".editor"):
            parts = [code, ".knapsack-console .knapsack-row", ".knapsack-output"]
            boxes = [
                page.locator(part).first.bounding_box()
                for part in [*parts, ".knapsack-hint"]
            ]
            for above, below in zip(boxes, boxes[1:]):
                assert abs(above["y"] + above["height"] - below["y"]) < 1.5
            assert page.get_by_role("button", name="Run", exact=True).is_visible()
            open_code(page)


def test_printing_shows_the_python_example(browser, url):
    """Paper has no use for buttons, whatever was open on the screen."""
    with example(browser, url) as page:
        open_code(page)
        page.emulate_media(media="print")
        cell = page.locator(".knapsack-cell")
        assert "from ortools.sat.python import cp_model" in cell.inner_text()
        assert "Total packed value: 1161" in cell.inner_text()
        for hidden in ("console", "hint", "tabs", "live"):
            assert not page.locator(f".knapsack-{hidden}").is_visible()


def test_changed_code_is_what_runs(browser, url):
    """The reader's own constraint counts, and nobody calls the result optimal."""
    with example(browser, url) as page:
        open_code(page)
        line = "model.maximize("
        replace(page, line, f"model.add(xs[2].plus(xs[14]).le(1));\n{line}")
        solve(page, button=0)
        assert "answer to your model: optimal" in status(page)
        assert [is_packed(page, i) for i in (2, 14)].count(True) == 1
        replace(page, line, f"model.add(xs[0].ge(2));\n{line}")
        assert "There is no solution" in solve(page, button=0)
        assert page.errors == []


def test_mistakes_in_the_code_are_shown(browser, url):
    """Readers will make them, and have to see what is wrong."""
    with example(browser, url) as page:
        open_code(page)
        replace(page, "model.maximize(", "model.maximise(")
        assert "maximise is not a function" in solve(page, button=0)
        replace(page, "model.maximise(", "model.maximize((")
        assert "SyntaxError" in solve(page, button=0)
        page.get_by_role("button", name="Reset").click()
        assert "1161" in solve(page, button=0)


def test_random_items_rewrite_the_code(browser, url):
    """The code always shows what the chart shows, and keeps other changes."""
    with example(browser, url) as page:
        open_code(page)
        replace(page, "// Now we solve", "// Now I solve")
        page.get_by_role("button", name="Python", exact=True).click()
        assert not code_field(page).is_visible()
        button = page.get_by_role("button", name="New random items")
        button.scroll_into_view_if_needed()
        before = button.bounding_box()["y"]
        button.click()
        assert code_field(page).is_visible()
        assert abs(button.bounding_box()["y"] - before) < 3
        code = code_field(page).input_value()
        assert "weights = [395, 658," not in code
        assert "// Now I solve" in code
        set_number(page, "Items", "3")
        set_number(page, "Capacity", "77")
        assert "const capacity = 77;" in code_field(page).input_value()
        set_number(page, "Capacity", "0")
        open_text(page).fill("5,20\n0,900\n7,30")
        assert "Total packed value: 900" in solve(page)
        assert "Value 900" in totals(page)
        assert page.errors == []


def test_code_changes_the_chart(browser, url):
    """Also the other way round, and it pauses for numbers it cannot read."""
    with example(browser, url) as page:
        open_code(page)
        replace(page, "capacity = 2000", "capacity = 2050")
        assert "of 2,050" in totals(page)
        assert "1168" in solve(page, button=0)
        replace(page, "capacity = 2050", "capacity = 2 * 1025")
        assert page.get_by_text("The chart is paused").is_visible()
        assert "1168" in solve(page, button=0)
        replace(page, "capacity = 2 * 1025", "capacity = 2000")
        assert "of 2,000" in totals(page)


def test_typing_in_the_editor(browser, url):
    """The visible code is a second copy below the text field: both must agree."""
    with example(browser, url) as page:
        editor = open_code(page)
        editor.press("Control+End")
        editor.type("// <done>\n\n")
        shown = page.locator(".editor pre")
        assert shown.text_content().startswith(editor.input_value())
        sizes = "e => [e.offsetWidth, e.offsetHeight, e.scrollWidth, e.scrollHeight]"
        a, b = editor.evaluate(sizes), shown.evaluate(sizes)
        assert a[:2] == b[:2]
        assert a[2] <= a[0] and a[3] <= a[1], "text would scroll away"


def test_stop_and_solve_again(browser, url):
    """Even code that never ends can be stopped."""
    with example(browser, url) as page:
        open_code(page)
        replace(page, "// Now we solve", "while (true);\n// Now we solve")
        page.locator(".knapsack-solve:visible").first.click()
        assert page.get_by_label("Capacity", exact=True).is_disabled()
        page.get_by_role("button", name="Stop").first.click()
        assert "Stopped" in status(page)
        replace(page, "while (true);", "")
        assert "1161" in solve(page)


def test_stopping_without_an_answer(browser, url):
    """A time limit is something readers will try, and no mistake in the code."""
    with example(browser, url) as page:
        open_code(page)
        replace(
            page,
            "await solver.solve(model);",
            "solver.parameters.maxTimeInSeconds = 0;\n"
            "console.log(await solver.solve(model)); /*",
        )
        replace(page, "solver.objectiveValue);", "solver.objectiveValue); */")
        assert solve(page, button=0).endswith("UNKNOWN\n")
        assert "answer to your model: unknown" in status(page)


def test_failed_download_can_be_repeated(browser, url):
    """The reader learns what happened and may try again without a reload."""
    for file in ("cpsat/worker.js", "cpsat/cpsat_core.wasm"):
        with example(browser, url) as page:
            pattern = f"**/widgets/{file}"
            page.context.route(pattern, lambda route: route.abort())
            assert "try again" in solve(page)
            page.context.unroute(pattern)
            assert "1161" in solve(page)
