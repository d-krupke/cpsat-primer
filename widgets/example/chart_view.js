// The chart of an example with its caption, created in December 2026.
import { element } from "../cpsat/html.js";
import { createChart } from "../cpsat/svg.js";
import { explain } from "../cpsat/tooltip.js";

/**
 * Replaces the picture of a figure in `root`, or comes first if there is none.
 * `original` is the structure that belongs to the original code.
 */
export function createChartView(root, { part, draw, caption }, original) {
  const view = element("div", "example-chart");
  const chart = createChart(draw);
  explain(chart.element);
  const text = element("p", "example-caption");
  view.append(chart.element, text);
  const picture = root.querySelector("figure :is(img, .plot)");
  if (picture) picture.replaceWith(view);
  else root.append(view);

  function show(structure) {
    const isEmpty = !structure?.[part].length;
    view.classList.toggle("stale", isEmpty);
    if (isEmpty) text.textContent = "The code did not find a solution to show.";
    else {
      text.innerHTML = caption(structure);
      chart.show(structure);
    }
  }
  show(original);
  return {
    show,
    /** The code has changed: this may no longer be its solution. */
    refresh(isOriginal) {
      if (isOriginal) return show(original);
      view.classList.add("stale");
      text.textContent = "Run the changed code to update the chart.";
    },
  };
}
