// The chart of an example with its caption, created in December 2026.
import { element } from "../cpsat/html.js";
import { createChart } from "../cpsat/svg.js";
import { explain } from "../cpsat/tooltip.js";

/**
 * Replaces the picture of a figure in `root`, or comes first if there is none.
 * `original` is the structure that belongs to the original code. `cell` has this
 * `code`, and can `toggle()` running it; it may only be used after an event.
 */
export function createChartView(root, chart, original, cell) {
  const { part, draw, caption, edit, hint } = chart;
  const view = element("div", "example-chart");
  const drawing = createChart(draw);
  const text = element("p", "example-caption");
  view.append(drawing.element, text);
  if (hint) view.append(element("p", "example-caption hint", hint));
  const picture = root.querySelector("figure :is(img, .plot)");
  if (picture) picture.replaceWith(view);
  else root.append(view);
  explain(drawing.element);
  let shown;
  let isBusy = false;
  let isWaiting = false; // for the solution after a change in the chart

  function show(structure) {
    isWaiting = false;
    const isEmpty = !structure?.[part].length;
    view.classList.toggle("stale", isEmpty);
    if (isEmpty) text.textContent = "The code did not find a solution to show.";
    else {
      text.innerHTML = caption(structure);
      shown = { ...structure, code: cell.code };
      drawing.show(shown);
    }
  }

  /** The code has changed: this may no longer be its solution. */
  function age() {
    view.classList.add("stale");
    text.textContent = "Run the changed code to update the chart.";
  }

  edit?.(drawing.element, {
    get shown() {
      return shown;
    },
    /** Change the code and solve it; until then, show `meanwhile`. */
    change(rewrite, meanwhile) {
      if (isBusy) return;
      isWaiting = true;
      cell.code = rewrite(cell.code);
      shown = { ...meanwhile, code: cell.code };
      drawing.show(shown);
      text.textContent = "Solving with the new costs…";
      cell.toggle();
    },
  });
  show(original);
  return {
    show,
    refresh(isOriginal) {
      if (isWaiting) return;
      if (isOriginal) show(original);
      else age();
    },
    set busy(value) {
      isBusy = value;
      view.classList.toggle("busy", value);
      if (value || !isWaiting) return;
      isWaiting = false; // it was stopped or has failed
      age();
    },
  };
}
