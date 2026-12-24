// A map in districts with short borders, created in December 2026.
import {
  exact,
  integer,
  isIndex,
  isListOf,
  nearest,
  range,
  scatter,
  total,
  voronoi,
} from "../geometry.js";

const [CELLS, COUNT] = [170, 6];
const BOX = [10, 10, 820, 550];
const TOLERANCE = 0.05;
const [BARS, BAR] = [848, 74]; // where they begin, and their distance
const keyOf = (a, b) => `${Math.min(a, b)}-${Math.max(a, b)}`;
const sizes = ({ people, district }) =>
  range(COUNT).map((d) =>
    total(range(people.length), (c) => (district[c] === d ? people[c] : 0)),
  );
const border = ({ edges, district }) =>
  total(edges, ({ a, b, length }) =>
    district[a] === district[b] ? 0 : length,
  );
const limits = ({ people }) => {
  const fair = total(people) / COUNT;
  return [
    Math.ceil(fair * (1 - TOLERANCE)),
    Math.floor(fair * (1 + TOLERANCE)),
  ];
};
function unfair(state) {
  const [low, high] = limits(state);
  return total(sizes(state), (n) => Math.max(0, low - n, n - high));
}

/** The bars with the people of every district, and how wide one person is. */
const widthOfOne = (state) => 130 / (limits(state)[1] * 1.5);
const bars = (state, counts) =>
  counts.map((n, d) => ({
    key: `bar-${d}`,
    tag: "rect",
    attrs: {
      x: BARS,
      y: 40 + d * BAR,
      width: Math.min(n * widthOfOne(state), 144),
      height: 22,
      rx: 3,
      class: "bar",
      fill: `var(--c${d})`,
    },
  }));

/** Whether all areas of a district are connected. */
function isConnected({ beside }, district, d) {
  const own = range(CELLS).filter((c) => district[c] === d);
  const found = new Set(own.slice(0, 1));
  for (const c of found)
    for (const b of beside[c]) if (district[b] === d) found.add(b);
  return own.length > 0 && found.size === own.length;
}

export default {
  title: "Districts",
  text: `Click or draw a box, and CP-SAT decides again which district the areas there
    belong to. The bars on the right show the number of people in each district.`,
  task: `Click in the middle of a district, and then where three districts meet.`,
  width: 1000,
  height: 560,
  size: { min: 4, max: 26, value: 14 },

  create(random) {
    let places = scatter(CELLS, random, BOX, 40);
    let cells = voronoi(places, BOX);
    for (let i = 0; i < 2; i++) {
      // More even cells
      places = cells.map(({ corners }) =>
        [0, 1].map((k) => total(corners, (p) => p[k]) / corners.length),
      );
      cells = voronoi(places, BOX);
    }
    const edges = cells.flatMap(({ corners, behind }, a) =>
      behind
        .map((b, k) => ({
          a,
          b,
          from: corners[k],
          to: corners[(k + 1) % corners.length],
        }))
        .filter(({ b }) => b > a)
        .map((edge) => ({
          ...edge,
          length: Math.round(exact(edge.from, edge.to)),
        })),
    );
    const beside = range(CELLS).map(() => []);
    for (const { a, b } of edges) {
      beside[a].push(b);
      beside[b].push(a);
    }
    // Every district grows in random directions.
    const district = range(CELLS).map(() => -1);
    scatter(COUNT, random, BOX, 220).forEach((point, d) => {
      const all = places.map((at, id) => ({ at, id }));
      district[nearest(all, point, 1)[0]] = d;
    });
    while (district.includes(-1)) {
      const c = integer(random, 0, CELLS - 1);
      const open = beside[c].filter((other) => district[other] < 0);
      if (district[c] >= 0 && open.length)
        district[open[integer(random, 0, open.length - 1)]] = district[c];
    }
    const people = places.map(() => integer(random, 1, 9));
    return { places, cells, edges, beside, people, district };
  },

  items: ({ places }) => places.map((at, id) => ({ id, at })),
  /** A district without any fixed area would not know where it is. */
  allow({ district }, ids) {
    const kept = new Set(ids);
    for (const d of range(COUNT)) {
      const own = range(CELLS).filter((c) => district[c] === d);
      if (own.every((c) => kept.has(c)))
        kept.delete(ids.filter((c) => district[c] === d).at(-1));
    }
    return [...kept];
  },
  answer: "a district from 0 to 5 for every area, all of them connected",
  isValid: (state, district) =>
    isListOf(district, CELLS, (d) => isIndex(d, COUNT)) &&
    range(COUNT).every((d) => isConnected(state, district, d)),

  cost: (state) => border(state) + 30 * unfair(state),
  numbers: (state) => ({
    "Length of borders": border(state).toLocaleString("en-US"),
    "People too many or few": unfair(state),
  }),

  pieces(state) {
    const { places, cells, edges, people, district } = state;
    const [low, high] = limits(state);
    const scale = widthOfOne(state);
    return [
      ...cells.map(({ corners }, c) => ({
        key: `area-${c}-${district[c]}`,
        tag: "polygon",
        attrs: {
          points: corners.map((p) => p.map((v) => v.toFixed(1))).join(" "),
          class: "area",
          style: `--shade: var(--c${district[c]})`,
        },
        items: [c],
        at: places[c],
        z: 0,
      })),
      ...edges
        .filter(({ a, b }) => district[a] !== district[b])
        .map(({ a, b, from, to }) => ({
          key: `border-${keyOf(a, b)}`,
          tag: "line",
          attrs: {
            x1: from[0],
            y1: from[1],
            x2: to[0],
            y2: to[1],
            class: "edge border",
          },
          items: [a, b],
          at: from,
        })),
      ...places.map(([cx, cy], c) => ({
        key: `people-${c}`,
        tag: "circle",
        attrs: { cx, cy, r: 1 + people[c] / 2, class: "people" },
        z: 2,
      })),
      ...bars(state, sizes(state)),
      ...sizes(state).flatMap((n, d) => {
        const y = 40 + d * BAR;
        const isFair = n >= low && n <= high;
        return [
          {
            key: `count-${d}`,
            tag: "text",
            attrs: {
              x: BARS,
              y: y - 13,
              class: isFair ? "left quiet" : "left wrong",
            },
            text: `${n} people`,
          },
          {
            key: `fair-${d}`,
            tag: "rect",
            attrs: {
              x: BARS + low * scale,
              y: y - 3,
              width: (high - low) * scale,
              height: 28,
              fill: "var(--ink)",
              "fill-opacity": 0.25,
            },
            z: 2,
          },
        ];
      }),
    ];
  },

  remains(state, free) {
    const district = state.district.map((d, c) => (free.includes(c) ? -1 : d));
    return bars(state, sizes({ ...state, district }));
  },

  data(state, free) {
    const { edges, beside, people, district } = state;
    const [low, high] = limits(state);
    const pairs = edges.map(({ a, b, length }) => [a, b, length]);
    return { pairs, beside, people, district, free, low, high, count: COUNT };
  },
  apply: (state, district) => ({ ...state, district }),
};
