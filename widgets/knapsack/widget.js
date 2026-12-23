// The knapsack example of the introduction, created in December 2026: readers
// change the code, watch CP-SAT's log, and pack items by hand. While the code is
// unchanged, it is the same model as in Python and also runs from that tab.
//
// `mount` puts a chart below the code, which `../cpsat/cell.js` makes runnable. The items are taken from the Python code and from then on live
// in the JavaScript code, see `code.js`; the chart rewrites them there. Solving
// always runs exactly the code that is shown, in `../cpsat/`.
// Idea, first version, and the animated platypus by Axel Wickman.
import { createCell } from "../cpsat/cell.js";
import { duration, element } from "../cpsat/html.js";
import { loadStyle } from "../cpsat/style.js";
import { createChart } from "./chart.js";
import {
  codeFor,
  hasOriginalModel,
  readInputs,
  readPython,
  writeInputs,
} from "./code.js";
import { CHART } from "./view.js";

const HINT = `Change anything and run it again. For example, forbid packing items 2
  and 14 together: <code>model.add(xs[2].plus(xs[14]).le(1));</code>`;

export async function mount(root) {
  const example = readPython(root.querySelector("pre").textContent);
  await loadStyle(new URL("widget.css", import.meta.url));
  const form = element("form", "knapsack", CHART);
  form.setAttribute("aria-labelledby", "knapsack-title");
  const solveButton = form.querySelector(".knapsack-solve");
  let cell;
  let shown; // the inputs in the chart, to notice changes of them
  const chart = createChart(form, (instance) => {
    cell.code = writeInputs(cell.code, instance);
  });

  function showInputs() {
    // The first call comes from `createCell`, before there is a cell.
    shown = cell ? readInputs(cell.code) : example;
    chart.instance = shown;
  }

  function setBusy(isBusy) {
    root.classList.toggle("solving", isBusy);
    chart.busy = isBusy;
    solveButton.textContent = isBusy ? "Stop" : solveButton.dataset.label;
  }

  function report(solved) {
    const time = duration(solved.wallTime ?? 0);
    const original = hasOriginalModel(cell.code);
    const message =
      original && solved.status === "OPTIMAL"
        ? `This is the best possible value. CP-SAT found and proved it in ${time}.`
        : `CP-SAT's answer to your model: ${solved.status.toLowerCase()}, after ${time}.`;
    chart.message = message;
    // In changed models, the first variables still are the items.
    const items = shown?.weights.length;
    if (items && solved.solution?.length >= items)
      chart.showSolution(solved.solution.slice(0, items), message, original);
  }

  cell = await createCell(root, {
    original: codeFor(example),
    hint: HINT,
    onChange: showInputs,
    onBusy: setBusy,
    onMessage: (text) => (chart.message = text),
    onSolved: report,
    canRun: () => form.reportValidity(),
  });
  root.append(form);
  // The browser only submits when all numbers in the chart are valid.
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    cell.toggle();
  });
}
