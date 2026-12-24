// Drawing with SVG for all interactive examples, created in December 2026.
const SVG = "http://www.w3.org/2000/svg";

/** Append a new element and return it. */
export function add(parent, name, attributes = {}, text = "") {
  const element = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes))
    element.setAttribute(key, value);
  element.textContent = text;
  parent.append(element);
  return element;
}

const isStill = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const BOX = ["x", "y", "width", "height"];
const boxOf = (element) =>
  Object.fromEntries(BOX.map((name) => [name, element.getAttribute(name)]));

/**
 * A chart in pixels: `draw(svg, data, width)` fills an empty SVG and returns its
 * height. It is repeated when the width changes. Rectangles with a `data-key`
 * move from their place in the last chart to the one in the next chart.
 */
export function createChart(draw) {
  const frame = document.createElement("div");
  const svg = add(frame, "svg", { role: "img", width: "100%" });
  let data;
  let drawn;

  function render(isNew) {
    const width = frame.clientWidth;
    if (!data || !width) return;
    const keyed = () => [...svg.querySelectorAll("[data-key]")];
    const before = new Map(keyed().map((e) => [e.dataset.key, boxOf(e)]));
    svg.replaceChildren();
    const height = draw(svg, data, width);
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.style.height = `${height}px`;
    drawn = width;
    if (!isNew || isStill()) return;
    for (const element of keyed()) {
      const from = before.get(element.dataset.key);
      if (!from) continue;
      const pixels = (box) =>
        Object.fromEntries(BOX.map((name) => [name, `${box[name]}px`]));
      const steps = [pixels(from), pixels(boxOf(element))];
      element.animate(steps, { duration: 450, easing: "ease-in-out" });
    }
  }
  new ResizeObserver(() => {
    if (frame.clientWidth !== drawn) render(false);
  }).observe(frame);
  return {
    element: frame,
    show(newData) {
      data = newData;
      render(true);
    },
  };
}
