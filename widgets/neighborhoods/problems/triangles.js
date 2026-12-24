// A triangulation with short edges, created in December 2026.
import {
  exact,
  isIndex,
  isListOf,
  range,
  scatter,
  shuffled,
  total,
  turn,
} from "../geometry.js";

const sides = ([a, b, c]) => [
  [a, b],
  [b, c],
  [a, c],
];
const middle = (points) =>
  [0, 1].map((k) => total(points, (p) => p[k]) / points.length);
const key = (list) => list.join("-");
const round = (points, t) =>
  total(sides(t), ([a, b]) => exact(points[a], points[b]));

function cross(points, [a, b], [c, d]) {
  if (a === c || a === d || b === c || b === d) return false;
  const [p, q, r, s] = [a, b, c, d].map((i) => points[i]);
  return turn(p, q, r) * turn(p, q, s) < 0 && turn(r, s, p) * turn(r, s, q) < 0;
}
const isInside = (p, [a, b, c]) => {
  const signs = [turn(a, b, p), turn(b, c, p), turn(c, a, p)].map(Math.sign);
  return signs.every((s) => s >= 0) || signs.every((s) => s <= 0);
};

/** Edges with the triangles beside them. */
function edgesOf(triangles) {
  const edges = new Map();
  for (const t of triangles)
    for (const side of sides(t)) {
      if (!edges.has(key(side))) edges.set(key(side), { side, beside: [] });
      edges.get(key(side)).beside.push(key(t));
    }
  return [...edges.values()];
}

const area = (points, triangles) =>
  total(triangles, (t) => Math.abs(turn(...t.map((i) => points[i]))));

export default {
  title: "Triangulation",
  text: `Click or draw a box, and CP-SAT removes the triangles there and fills the
    hole again with the shortest possible edges.`,
  task: `Set the size to 2 and let it run automatically until it is stuck. Then increase the size.`,
  width: 1000,
  height: 560,
  size: { min: 2, max: 30, value: 14 },
  most: 30,

  create(random) {
    const points = scatter(75, random, [20, 20, 980, 540], 62);
    const pairs = range(points.length).flatMap((b) =>
      range(b).map((a) => [a, b]),
    );
    const edges = [];
    for (const pair of shuffled(pairs, random))
      if (!edges.some((edge) => cross(points, edge, pair))) edges.push(pair);
    const has = new Set(edges.map(key));
    const triangles = edges.flatMap(([a, b]) =>
      range(points.length)
        .filter((c) => c > b && has.has(`${a}-${c}`) && has.has(`${b}-${c}`))
        .map((c) => [a, b, c])
        .filter((t) =>
          points.every(
            (p, i) =>
              t.includes(i) ||
              !isInside(
                p,
                t.map((j) => points[j]),
              ),
          ),
        ),
    );
    return { points, triangles };
  },

  items: ({ points, triangles }) =>
    triangles.map((t) => ({ id: key(t), at: middle(t.map((i) => points[i])) })),
  /** Clicks on a grid, as the triangles change. */
  centers: () =>
    range(66).map((i) => ({
      at: [50 + 90 * (i % 11), 40 + 96 * Math.floor(i / 11)],
    })),
  answer: "a list of triangles [a, b, c] with a < b < c that fill the hole",
  isValid({ points, triangles }, filling, free) {
    const isTriangle = (t) =>
      isListOf(t, 3, (p, i) => isIndex(p, points.length) && !(p <= t[i - 1]));
    if (!isListOf(filling, undefined, isTriangle)) return false;
    const isFree = (t) => free.includes(key(t));
    const all = [...triangles.filter((t) => !isFree(t)), ...filling];
    return (
      area(points, filling) === area(points, triangles.filter(isFree)) &&
      edgesOf(all).every(({ beside }) => beside.length <= 2)
    );
  },

  cost: ({ points, triangles }) =>
    total(edgesOf(triangles), ({ side: [a, b] }) =>
      exact(points[a], points[b]),
    ),
  numbers(state) {
    const length = Math.round(this.cost(state)).toLocaleString("en-US");
    return { "Length of all edges": length };
  },

  pieces({ points, triangles }) {
    return [
      ...triangles.map((t) => {
        const corners = t.map((i) => points[i]);
        // Long triangles look darker, so that the picture gets lighter.
        const opacity = Math.min(0.55, (round(points, t) / 1000) ** 1.5 * 0.4);
        const attrs = {
          points: corners.join(" "),
          class: "face",
          "fill-opacity": opacity.toFixed(3),
        };
        return {
          key: key(t),
          tag: "polygon",
          attrs,
          items: [key(t)],
          at: middle(corners),
          z: 0,
        };
      }),
      ...edgesOf(triangles).map(({ side: [a, b], beside }) => {
        const [[x1, y1], [x2, y2]] = [points[a], points[b]];
        const attrs = { x1, y1, x2, y2, class: "edge thin" };
        const items = beside.length > 1 ? beside : [];
        return {
          key: `edge-${a}-${b}`,
          tag: "line",
          attrs,
          items,
          all: true,
          at: middle([points[a], points[b]]),
        };
      }),
      ...points.map(([cx, cy], i) => ({
        key: `point-${i}`,
        tag: "circle",
        attrs: { cx, cy, r: 4.5, class: "dot in" },
        z: 2,
      })),
    ];
  },

  data: ({ points, triangles }, free) => ({
    points,
    hole: triangles.filter((t) => free.includes(key(t))),
  }),
  apply: (state, filling, free) => ({
    ...state,
    triangles: [
      ...state.triangles.filter((t) => !free.includes(key(t))),
      ...filling,
    ],
  }),
};
