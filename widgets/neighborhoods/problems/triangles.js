// A triangulation with short edges, created in December 2026.
import {
  formatPlaces,
  putOnMap,
  readPlaces,
  shrink,
} from "../../instances/places.js";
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
const BOX = [20, 20, 980, 540];
const middle = (points) =>
  [0, 1].map((k) => total(points, (p) => p[k]) / points.length);
const key = (list) => list.join("-");
const around = (points, t) =>
  total(sides(t), ([a, b]) => exact(points[a], points[b]));
/** Rounded like in the code, so that both agree on what is better. */
const length = (a, b) => Math.round(10 * exact(a, b)) / 10;

function cross(points, [a, b], [c, d]) {
  if (a === c || a === d || b === c || b === d) return false;
  const [p, q, r, s] = [a, b, c, d].map((i) => points[i]);
  return turn(p, q, r) * turn(p, q, s) < 0 && turn(r, s, p) * turn(r, s, q) < 0;
}
/** Such an edge would have a triangle without an area beside it. */
const hasPointOn = (points, [a, b]) => {
  const [p, q] = [points[a], points[b]];
  const isBetween = (r) =>
    turn(p, q, r) === 0 &&
    (r[0] - p[0]) * (r[0] - q[0]) + (r[1] - p[1]) * (r[1] - q[1]) < 0;
  return points.some(isBetween);
};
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
    const points = scatter(75, random, BOX, 62);
    return this.start({ points, at: points }, random);
  },

  hint: `One point per line, like <code>120,45</code>. With the first line
    <code>name,lat,lon</code>, real places work, too.`,
  format: ({ at }) => formatPlaces(at, 560),
  read(text) {
    const description = { what: "points", example: "120,45" };
    const limits = { least: 3, most: 200, coarse: 500 };
    const found = readPlaces(text, { ...description, ...limits });
    // Whole numbers, so that it is always certain what is on a line.
    const points = found.places.map((p) => p.map(Math.round));
    const seen = new Set(points.map(String));
    if (seen.size < points.length)
      throw new Error(
        `${
          points.length - seen.size
        } of the points are at the same place as others.`,
      );
    if (points.every((p) => turn(points[0], points[1], p) === 0))
      throw new Error("All points are on one line, so there are no triangles.");
    const at = putOnMap(found.places, BOX, 560);
    return { instance: { points, at }, notes: found.notes };
  },
  /** Adds edges in a random order as long as they do not cross. */
  start(instance, random) {
    const { points } = instance;
    const pairs = range(points.length).flatMap((b) =>
      range(b).map((a) => [a, b]),
    );
    const edges = [];
    for (const pair of shuffled(pairs, random))
      if (
        !edges.some((edge) => cross(points, edge, pair)) &&
        !hasPointOn(points, pair)
      )
        edges.push(pair);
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
    return { ...instance, triangles };
  },

  items: ({ at, triangles }) =>
    triangles.map((t) => ({ id: key(t), at: middle(t.map((i) => at[i])) })),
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
      length(points[a], points[b]),
    ),
  numbers(state) {
    const length = Math.round(this.cost(state)).toLocaleString("en-US");
    return { "Length of all edges": length };
  },

  pieces({ at: points, triangles }) {
    const radius = 4.5 * shrink(points.length, 75);
    return [
      ...triangles.map((t) => {
        const corners = t.map((i) => points[i]);
        // Long triangles look darker, so that the picture gets lighter.
        const opacity = Math.min(0.55, (around(points, t) / 1000) ** 1.5 * 0.4);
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
        attrs: { cx, cy, r: radius, class: "dot in" },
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
