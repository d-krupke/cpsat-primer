// Draws the items by weight and value, created in December 2026.
// Clicking near a dot calls `onToggle(item)`, pointing at one `onPoint(item)`
// (`undefined` when leaving). See `drag.js` for moving dots, and `keys.js` for
// using the chart without a pointer.
import { enableDragging } from "./drag.js";
import { enableKeys } from "./keys.js";

const SVG = "http://www.w3.org/2000/svg";
const MARGIN = { top: 26, right: 10, bottom: 42, left: 44 };
const REACH = 24; // how far from a dot a click may be, in pixels

function add(parent, name, attributes, text = "") {
  const element = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes))
    element.setAttribute(key, value);
  element.textContent = text;
  parent.append(element);
  return element;
}

/** About four round numbers from 0 to at least `max`. */
export function ticks(max) {
  const rough = Math.max(max, 1) / 4;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = Math.max(
    1,
    [1, 2, 2.5, 5, 10].map((f) => f * power).find((s) => s >= rough),
  );
  const count = Math.ceil(Math.max(max, 1) / step);
  return Array.from({ length: count + 1 }, (_, i) => i * step);
}

/** `onMove(item, weight, value)` reports a dropped dot. */
export function createPlot(svg, { onToggle, onPoint, onMove, isLocked }) {
  let instance;
  let packing = new Set();
  let dots = [];
  let pointed;
  let drawn; // the width of the chart when it was last drawn
  let scales; // from numbers to pixels and back

  function draw() {
    const width = svg.clientWidth;
    if (!instance || !width) return;
    const height = Math.round(Math.min(340, Math.max(240, width * 0.5)));
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.style.height = `${height}px`;
    svg.replaceChildren();
    const { weights, values } = instance;
    const right = width - MARGIN.right;
    const bottom = height - MARGIN.bottom;
    const xTicks = ticks(Math.max(...weights));
    const yTicks = ticks(Math.max(...values));
    const x = (w) => MARGIN.left + (w / xTicks.at(-1)) * (right - MARGIN.left);
    const y = (v) => bottom - (v / yTicks.at(-1)) * (bottom - MARGIN.top);

    for (const tick of yTicks) {
      const at = y(tick);
      add(svg, "line", {
        class: "grid",
        x1: MARGIN.left,
        x2: right,
        y1: at,
        y2: at,
      });
      const place = { x: MARGIN.left - 8, y: at + 4, "text-anchor": "end" };
      add(svg, "text", place, short(tick));
    }
    for (const tick of xTicks) {
      const anchor = tick === xTicks.at(-1) ? "end" : "middle";
      const place = { x: x(tick), y: bottom + 18, "text-anchor": anchor };
      add(svg, "text", place, short(tick));
    }
    add(svg, "text", { x: 0, y: 12 }, "Value");
    const middle = (MARGIN.left + right) / 2;
    const title = { x: middle, y: height - 6, "text-anchor": "middle" };
    add(svg, "text", title, "Weight");
    scales = {
      place: (weight, value) => ({ cx: x(weight), cy: y(value) }),
      numbers(cx, cy) {
        const share = (n) => Math.min(1, Math.max(0, n));
        const across = share((cx - MARGIN.left) / (right - MARGIN.left));
        const up = share((bottom - cy) / (bottom - MARGIN.top));
        return {
          weight: Math.round(across * xTicks.at(-1)),
          value: Math.round(up * yTicks.at(-1)),
        };
      },
    };
    const r = weights.length > 1000 ? 3 : weights.length > 300 ? 4 : 5;
    dots = weights.map((weight, i) => {
      const { cx, cy } = scales.place(weight, values[i]);
      return { cx, cy, circle: add(svg, "circle", { cx, cy, r }) };
    });
    dots[pointed]?.circle.classList.add("pointed");
    drawn = width;
    markPacked();
  }

  function markPacked() {
    dots.forEach(({ circle }, i) =>
      circle.classList.toggle("packed", packing.has(i)),
    );
  }

  function nearest(event) {
    const box = svg.getBoundingClientRect();
    let best;
    let distance = REACH;
    dots.forEach(({ cx, cy }, i) => {
      const d = Math.hypot(
        cx - event.clientX + box.left,
        cy - event.clientY + box.top,
      );
      if (d < distance) [best, distance] = [i, d];
    });
    return best;
  }

  /** `numbers` are those of a dot that is being moved. */
  function point(item, numbers) {
    dots[pointed]?.circle.classList.remove("pointed");
    dots[item]?.circle.classList.add("pointed");
    pointed = item;
    onPoint(item, numbers);
  }

  /** Show the dot at a position in pixels, but only where numbers are. */
  function move(item, { cx, cy }) {
    const numbers = scales.numbers(cx, cy);
    const place = scales.place(numbers.weight, numbers.value);
    const { circle } = dots[item];
    circle.setAttribute("cx", place.cx);
    circle.setAttribute("cy", place.cy);
    point(item, numbers);
    return numbers;
  }

  const isDragging = enableDragging(svg, {
    find: (event) => (isLocked() ? undefined : nearest(event)),
    origin: (item) => dots[item],
    move,
    drop(item, { weight, value }) {
      const { weights, values } = instance;
      if (isLocked() || (weights[item] === weight && values[item] === value))
        draw();
      else onMove(item, weight, value);
    },
    cancel: draw,
  });
  svg.addEventListener("pointermove", (event) => {
    if (!isDragging()) point(nearest(event));
  });
  svg.addEventListener("pointerleave", (event) => {
    if (!isDragging()) point(undefined);
  });
  svg.addEventListener("click", (event) => {
    const item = nearest(event);
    if (item === undefined) return;
    onToggle(item);
    point(item);
  });
  enableKeys(svg, {
    items: () => instance,
    current: () => pointed,
    point,
    onToggle,
  });
  new ResizeObserver(() => {
    if (svg.clientWidth !== drawn) draw();
  }).observe(svg.parentElement);

  return {
    showInstance(newInstance) {
      instance = newInstance;
      pointed = undefined;
      draw();
    },
    showPacking(newPacking) {
      packing = newPacking;
      markPacked();
    },
  };
}

const short = (n) =>
  n.toLocaleString("en-US", { notation: n >= 10_000 ? "compact" : "standard" });
