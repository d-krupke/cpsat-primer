// A directed graph with the chosen round trip, created in December 2026. With
// `code`, the costs that can be changed there look like fields, see `edit_costs.js`.
import { add } from "../cpsat/svg.js";
import { keyOf, readCosts, writeCost } from "./circuit_code.js";
import { editCosts } from "./edit_costs.js";

const RADIUS = 15; // of a node
const FEW = 60; // edges that can be shown with their costs

export function drawCircuit(svg, { circuits: [arcs], code = "" }, width) {
  const written = readCosts(code);
  const edges = arcs.filter(({ from, to }) => from !== to);
  const nodes = [...new Set(edges.flatMap(({ from, to }) => [from, to]))];
  nodes.sort((a, b) => a - b);
  const height = Math.round(Math.min(380, Math.max(260, width * 0.55)));
  const [cx, cy] = [width / 2, height / 2];
  const reach = Math.min(cx, cy) - RADIUS - 14;
  // Four nodes make a square, with the first one at the top left.
  const first = nodes.length === 4 ? -0.75 * Math.PI : -0.5 * Math.PI;
  const wide = Math.min(1.7, (cx - RADIUS - 14) / reach);
  const places = new Map(
    nodes.map((node, i) => {
      const angle = first + (2 * Math.PI * i) / nodes.length;
      const [x, y] = [Math.cos(angle) * wide, Math.sin(angle)];
      return [node, [cx + reach * x, cy + reach * y]];
    }),
  );

  const isFew = edges.length <= FEW;
  const shown = edges.filter(({ isUsed }) => isFew || isUsed);
  shown.sort((a, b) => a.isUsed - b.isUsed); // the tour on top
  const labels = [];
  for (const { from, to, cost, isUsed } of shown) {
    const [start, end] = [places.get(from), places.get(to)];
    const [dx, dy] = [end[0] - start[0], end[1] - start[1]];
    const length = Math.hypot(dx, dy);
    // Bent to its right, so that the edge back has its own place.
    const side = [-dy / length, dx / length];
    const bend = [0, 1].map(
      (i) => (start[i] + end[i]) / 2 + side[i] * length * 0.13,
    );
    const shorten = (place, by) => {
      const away = Math.hypot(bend[0] - place[0], bend[1] - place[1]);
      return [0, 1].map((i) => place[i] + ((bend[i] - place[i]) * by) / away);
    };
    const [a, b] = [shorten(start, RADIUS), shorten(end, RADIUS + 8)];
    const group = add(svg, "g", { class: isUsed ? "edge used" : "edge" });
    add(group, "path", { d: `M${a} Q${bend} ${b}` });
    add(group, "path", { class: "tip", d: arrow(bend, shorten(end, RADIUS)) });
    if (isFew && cost !== null)
      labels.push({ at: along(a, bend, b, 0.36), from, to, cost, isUsed });
  }
  for (const { at, from, to, cost, isUsed } of labels) {
    const [x, y] = at;
    const attributes = { class: isUsed ? "cost used" : "cost" };
    const isField = written.get(keyOf({ from, to })) === cost;
    if (isField)
      Object.assign(attributes, {
        "data-edge": keyOf({ from, to }),
        "data-cost": cost,
        tabindex: 0,
        role: "button",
        "aria-label": `Cost from ${from} to ${to}: ${cost}`,
      });
    const label = add(svg, "g", attributes);
    const half = 6 + 4.2 * String(cost).length;
    const box = { x: x - half, y: y - 11, width: 2 * half, height: 22, rx: 3 };
    if (isField) add(label, "rect", box);
    add(label, "text", { x, y }, String(cost));
  }
  for (const [node, [x, y]] of places) {
    add(svg, "circle", { cx: x, cy: y, r: RADIUS });
    add(svg, "text", { x, y, class: "node" }, String(node));
  }
  // The parts of an image would be hidden from screen readers.
  svg.setAttribute("role", written.size ? "group" : "img");
  svg.setAttribute("aria-label", describe(edges));
  return height;
}

/** A point on the curve, for example in its middle at 0.5. */
const along = (a, bend, b, t) =>
  [0, 1].map(
    (i) => (1 - t) ** 2 * a[i] + 2 * t * (1 - t) * bend[i] + t ** 2 * b[i],
  );

function arrow(from, [x, y]) {
  const length = Math.hypot(x - from[0], y - from[1]);
  const [dx, dy] = [(x - from[0]) / length, (y - from[1]) / length];
  const back = (side) => [
    x - 11 * dx - side * 5 * dy,
    y - 11 * dy + side * 5 * dx,
  ];
  return `M${[x, y]} L${back(1)} L${back(-1)} Z`;
}

function describe(edges) {
  const used = edges.filter(({ isUsed }) => isUsed);
  const steps = used.map(({ from, to }) => `${from} to ${to}`);
  return `Graph with ${edges.length} edges. Used: ${steps.join(", ")}.`;
}

/** Below the chart: what the round trip costs. */
export function circuitCaption({ circuits: [arcs] }) {
  const used = arcs.filter(({ isUsed }) => isUsed);
  if (used.some(({ cost, from, to }) => cost === null && from !== to))
    return "The thick edges are the solution.";
  const costs = used.map(({ cost }) => cost ?? 0);
  const total = costs.reduce((sum, cost) => sum + cost, 0);
  return `The thick edges are the solution. Together, they cost ${total}.`;
}

/** `page` is what `chart_view.js` offers to change the code. */
export function editCircuit(frame, page) {
  editCosts(frame, (key, cost) =>
    page.change((code) => writeCost(code, key, cost), {
      circuits: [withCost(page.shown.circuits[0], key, cost)],
    }),
  );
}

const withCost = (arcs, key, cost) =>
  arcs.map((arc) => (keyOf(arc) === key ? { ...arc, cost } : arc));
