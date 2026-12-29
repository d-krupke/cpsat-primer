// Runs an example of the chapters, created in December 2026.
//
//   <!-- widget: example/circuit -->
//   (the Python code and perhaps its output)
//   <!-- /widget -->
//
// The JavaScript version is `code/circuit.js`; `tests/test_chapter_examples.py`
// compares it with the chapter. If the Python code is spread over the text, put
// both markers without anything in between after it: readers can then unfold the
// complete example in JavaScript. Between the markers, there may also be a figure:
// examples in `charts.js` replace its picture by a chart of the solution.
import { CHARTS } from "./charts.js";
import { createChartView } from "./chart_view.js";
import { createCell } from "../cpsat/cell.js";
import { element } from "../cpsat/html.js";
import { loadStyle } from "../cpsat/style.js";

const HINT = `Change anything and run it again. Names are like in Python:
  <code>model.add_no_overlap(…)</code> is <code>model.addNoOverlap(…)</code>, and
  <code>x + y &lt;= 5</code> is <code>x.plus(y).le(5)</code>.`;

export async function mount(root) {
  const name = root.dataset.argument;
  const chosen = CHARTS[name];
  const [code, structure] = await Promise.all([
    load(`${name}.js`),
    chosen?.draw && load(`${name}.json`),
    loadStyle(new URL("widget.css", import.meta.url)),
  ]);
  const { create = createChartView, start = (code) => code } = chosen ?? {};
  const original = start(code.trimEnd());
  let cell;
  const access = {
    get code() {
      return cell?.code ?? original;
    },
    set code(changed) {
      cell.code = changed;
    },
    toggle: () => cell.toggle(),
  };
  const solved = structure && JSON.parse(structure);
  const chart = chosen && create(root, chosen, solved, access);
  let place = root;
  if (!root.querySelector(":scope > .listing")) {
    const title = "Run and change the complete example in JavaScript";
    place = element("details", "example-folded", `<summary>${title}</summary>`);
    root.append(place);
  }
  cell = await createCell(place, {
    original,
    hint: HINT,
    onChange: (isOriginal) => chart?.refresh(isOriginal),
    onBusy: (isBusy) => chart && (chart.busy = isBusy),
    onMessage: (text) => chart?.report?.(text),
    onLine: (line) => chart?.print?.(line),
    onSolved: ({ structure }) => chart?.show(structure),
  });
}

async function load(name) {
  const response = await fetch(new URL(`code/${name}`, import.meta.url));
  if (!response.ok) throw new Error(`code/${name} is missing`);
  return response.text();
}
