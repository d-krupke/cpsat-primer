// Runs an example of the chapters, created in December 2026.
//
//   <!-- widget: example/circuit -->
//   (the Python code and perhaps its output)
//   <!-- /widget -->
//
// The JavaScript version is `code/circuit.js`; `tests/test_chapter_examples.py`
// compares it with the chapter. If the Python code is spread over the text, put
// both markers without anything in between after it: readers can then unfold the
// complete example in JavaScript.
import { createCell } from "../cpsat/cell.js";
import { element } from "../cpsat/html.js";
import { loadStyle } from "../cpsat/style.js";

const HINT = `Change anything and run it again. Names are like in Python:
  <code>model.add_no_overlap(…)</code> is <code>model.addNoOverlap(…)</code>, and
  <code>x + y &lt;= 5</code> is <code>x.plus(y).le(5)</code>.`;

export async function mount(root) {
  const file = new URL(`code/${root.dataset.argument}.js`, import.meta.url);
  const [response] = await Promise.all([
    fetch(file),
    loadStyle(new URL("widget.css", import.meta.url)),
  ]);
  if (!response.ok) throw new Error(`${file} is missing`);
  const original = (await response.text()).trimEnd();
  let place = root;
  if (!root.querySelector(":scope > .listing")) {
    const title = "Run and change the complete example in JavaScript";
    place = element("details", "example-folded", `<summary>${title}</summary>`);
    root.append(place);
  }
  await createCell(place, { original, hint: HINT });
}
