"""Runs the translated examples of the chapters in browsers, December 2026.

`tests/test_chapter_examples.py` checks that they are right; this is about the
way the website runs them, with the solver in the background of a page.
"""

import json

from book.config import ROOT

SOURCES = sorted((ROOT / "widgets" / "example" / "code").glob("*.js"))
NO_SOLUTION = {"assumptions", "integer_infeasibility"}
RUN = """async (codes) => {
  const { CodeRunner } = await import("/widgets/cpsat/client.js");
  const runner = new CodeRunner();
  const results = {};
  for (const [name, code] of codes) {
    const lines = [];
    const solved = await runner.run(code, (line) => lines.push(line));
    results[name] = { ...solved, lines };
  }
  return results;
}"""


def test_all_examples_run_one_after_the_other(browser, url):
    """They share one worker, like examples that a reader runs in turn."""
    # Examples that only build a model are solved as well.
    header = 'import { CpSolver as Extra } from "cpsat";\n'
    footer = '\nif (typeof solver === "undefined") await new Extra().solve(model);'
    codes = [[p.stem, header + p.read_text("utf-8") + footer] for p in SOURCES]
    page = browser.new_page()
    page.goto(url)
    results = page.evaluate(RUN, codes)
    page.close()
    assert results.keys() == {path.stem for path in SOURCES}
    for name, result in results.items():
        expected = "INFEASIBLE" if name in NO_SOLUTION else "OPTIMAL"
        if name == "solution_callback":
            expected = result["status"]  # it may stop before the proof
            assert expected in {"OPTIMAL", "FEASIBLE"}
        assert result["status"] == expected, (name, json.dumps(result))
    assert results["first_model"]["lines"] == ["OPTIMAL", "x=0,  y=30"]
    assert "meeting_c starts at 16" in "\n".join(results["meetings"]["lines"])


def test_results_without_await_stay_in_their_run(browser, url):
    """Python has no `await`, so readers will forget it."""
    code = """import { CpModel, CpSolver } from "cpsat";
    new CpSolver().solve(new CpModel()).then((status) => console.log(status));"""
    page = browser.new_page()
    page.goto(url)
    results = page.evaluate(RUN, [["first", code], ["second", "console.log(1)"]])
    page.close()
    assert results["first"]["lines"] == ["OPTIMAL"]
    assert results["second"]["lines"] == ["1"]


def test_tells_when_the_solver_begins(browser, url):
    """Code may solve for long without printing; it is no longer loading then."""
    code = """import { CpModel, CpSolver } from "cpsat";
    await new CpSolver().solve(new CpModel());
    console.log("done");"""
    script = """async (code) => {
      const { CodeRunner } = await import("/widgets/cpsat/client.js");
      const events = [];
      const add = (line) => events.push(line);
      await new CodeRunner().run(code, add, () => add("begins"));
      return events;
    }"""
    page = browser.new_page()
    page.goto(url)
    assert page.evaluate(script, code) == ["begins", "done"]
    page.close()
