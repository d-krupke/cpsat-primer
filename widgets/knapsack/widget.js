// The knapsack example of the introduction, created in December 2026: readers
// change the code, watch CP-SAT's log, and pack items by hand. While the code is
// unchanged, it is the same model as in Python and also runs from that tab.
//
// `mount` puts an editable JavaScript version beside the Python example and a
// chart below it. The items are taken from the Python code and from then on live
// in the JavaScript code, see `code.js`; the chart rewrites them there. Solving
// always runs exactly the code that is shown, in `../cpsat/`.
// Idea, first version, and the animated platypus by Axel Wickman.
import { CodeRunner } from "../cpsat/client.js";
import { createEditor } from "../cpsat/editor.js";
import { loadStyle } from "../cpsat/style.js";
import { createChart } from "./chart.js";
import {
  codeFor,
  hasOriginalModel,
  readInputs,
  readPython,
  writeInputs,
} from "./code.js";
import { CHART, CONSOLE, TABS, duration, element } from "./view.js";

const HINTS = {
  python: `Runs on your device, using the JavaScript version of this code.`,
  changed: `You have changed the JavaScript version, so Run continues there.
    Reset it to run the code above.`,
  javascript: `Change anything and run it again. For example, forbid packing items 2
    and 14 together: <code>model.add(xs[2].plus(xs[14]).le(1));</code>`,
};

export async function mount(root) {
  const example = readPython(root.querySelector("pre").textContent);
  const [editor] = await Promise.all([
    createEditor("Editable JavaScript", update),
    loadStyle(new URL("widget.css", import.meta.url)),
  ]);
  const [python, printed] = root.querySelectorAll(":scope > .listing");
  const tabs = element("div", "knapsack-tabs", TABS);
  const live = element("div", "knapsack-live", "");
  const hint = element("p", "knapsack-hint", "");
  const run = element("div", "knapsack-console", CONSOLE);
  const form = element("form", "knapsack", CHART);
  form.id = "knapsack";
  form.setAttribute("aria-labelledby", "knapsack-title");
  live.append(editor.element);
  // Like a cell of a notebook: the code, the bar that runs it, and its output.
  const cell = element("div", "knapsack-cell", "");
  python.before(cell);
  cell.append(tabs, python, live, run, printed, hint);
  root.append(form);

  const button = (name) => root.querySelector(`button[name=${name}]`);
  const output = run.querySelector(".knapsack-output");
  const progress = run.querySelector(".knapsack-progress");
  const solveButtons = root.querySelectorAll(".knapsack-solve");
  const runner = new CodeRunner();
  let shown; // the inputs in the chart, to notice changes of them
  let solving = false;
  let language = "python";
  const chart = createChart(form, (instance) => {
    editor.code = writeInputs(editor.code, instance);
    update();
    showLanguage("javascript");
  });

  /** Everything that depends on the code, after any change of it. */
  function update() {
    const instance = readInputs(editor.code);
    chart.instance = instance;
    shown = instance;
    output.textContent = isOriginal()
      ? printed.textContent
      : "Run the code to see the log of CP-SAT and the result.";
    refresh();
  }

  /** The Python code never changes, so only the original matches it. */
  const isOriginal = () => editor.code === codeFor(example);

  function refresh() {
    const changed = language === "python" && !isOriginal();
    python.hidden = language !== "python";
    live.hidden = language === "python";
    // Results of changed code must not appear below the Python code.
    output.hidden = changed;
    printed.hidden = !changed;
    hint.innerHTML = HINTS[changed ? "changed" : language];
    for (const name of ["python", "javascript"])
      button(name).setAttribute("aria-pressed", String(name === language));
  }

  /** What the reader looks at should not move when something above it does. */
  function inPlace(change) {
    const anchor = form.contains(document.activeElement) ? form : tabs;
    const before = anchor.getBoundingClientRect().top;
    change();
    const moved = anchor.getBoundingClientRect().top - before;
    scrollBy({ top: moved, behavior: "instant" });
  }

  function showLanguage(name) {
    language = name;
    inPlace(refresh);
  }

  function print(text) {
    // Follow the output unless the reader has scrolled back.
    const end = output.scrollHeight - output.clientHeight;
    const follow = end - output.scrollTop < 4;
    output.append(text);
    if (follow) output.scrollTop = output.scrollHeight;
  }

  function setSolving(busy) {
    solving = busy;
    root.classList.toggle("solving", busy);
    chart.busy = busy;
    editor.readOnly = busy;
    button("reset").disabled = busy;
    for (const solve of solveButtons)
      solve.textContent = busy ? "Stop" : solve.dataset.label;
  }

  async function solve() {
    let started = false;
    if (!isOriginal()) showLanguage("javascript");
    inPlace(() => output.classList.add("used"));
    output.textContent = "";
    setSolving(true);
    say("Loading the solver…");
    try {
      const solved = await runner.run(editor.code, (line) => {
        if (!started) say("Solving…");
        started = true;
        print(`${line}\n`);
      });
      report(solved);
    } catch (error) {
      const stopped = error.name === "AbortError";
      print(`${started ? "\n" : ""}${error.message}\n`);
      say(stopped ? "Stopped." : `Your code did not finish: ${error.message}`);
    } finally {
      setSolving(false);
    }
  }

  function say(text) {
    progress.textContent = text;
    chart.message = text;
  }

  function report(solved) {
    if (!solved) return say("The code ran without solving a model.");
    const time = duration(solved.wallTime ?? 0);
    const original = hasOriginalModel(editor.code);
    const message =
      original && solved.status === "OPTIMAL"
        ? `This is the best possible value. CP-SAT found and proved it in ${time}.`
        : `CP-SAT's answer to your model: ${solved.status.toLowerCase()}, after ${time}.`;
    say(message);
    progress.textContent = `Finished in ${time}.`;
    // In changed models, the first variables still are the items.
    const items = shown?.weights.length;
    if (items && solved.solution?.length >= items)
      chart.showSolution(solved.solution.slice(0, items), message, original);
  }

  button("python").addEventListener("click", () => showLanguage("python"));
  button("javascript").addEventListener("click", () =>
    showLanguage("javascript"),
  );
  button("reset").addEventListener("click", () => {
    editor.code = codeFor(example);
    progress.textContent = "";
    update();
  });
  button("expand").addEventListener("click", ({ target }) => {
    const expanded = output.classList.toggle("expanded");
    target.setAttribute("aria-expanded", String(expanded));
    target.textContent = expanded ? "Shorter log" : "Full log";
    output.scrollTop = expanded ? 0 : output.scrollHeight;
  });
  // The browser only submits, and so solves, when all numbers are valid.
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (solving) runner.stop();
    else solve();
  });
  editor.code = codeFor(example);
  update();
}
