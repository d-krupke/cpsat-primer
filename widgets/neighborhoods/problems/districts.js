// A map in districts with short borders, created in December 2026.
import {
  formatPlaces,
  putOnMap,
  readPlaces,
  shrink,
} from "../../instances/places.js";
import { integer as numberTo } from "../../instances/table.js";
import {
  integer,
  isIndex,
  isListOf,
  nearest,
  range,
  scatter,
  total,
  voronoi,
} from "../geometry.js";
import { createMap, grow, reachable, spread } from "./map.js";

const [CELLS, COUNT] = [170, 6];
const BOX = [10, 10, 820, 550];
const INSIDE = [30, 30, 800, 530]; // for the centers of areas that are not from here
const TOLERANCE = 0.05;
const PENALTY = 30; // for everybody too many or too few, in units of border
const BARS = 848; // where they begin
/** The distance between two bars. */
const barOf = (count) => Math.min(70, 470 / count);
const TOP = 92; // of the first bar, below the target
const show = (n) => n.toLocaleString("en-US");
/** Large numbers of people have to fit above the bars. */
const short = (n) =>
  n < 1e5
    ? show(n)
    : n.toLocaleString("en-US", {
        notation: "compact",
        maximumSignificantDigits: 3,
      });
const rangeOf = ({ people, count }) => {
  const [low, high] = limits({ people, count });
  return `${show(low)} to ${show(high)}`;
};
const targetOf = ({ people, count }) => Math.round(total(people) / count);
const keyOf = (a, b) => `${Math.min(a, b)}-${Math.max(a, b)}`;
const sizes = ({ people, district, count }) =>
  range(count).map((d) =>
    total(range(people.length), (c) => (district[c] === d ? people[c] : 0)),
  );
const border = ({ edges, district }) =>
  total(edges, ({ a, b, length }) =>
    district[a] === district[b] ? 0 : length,
  );
const limits = ({ people, count }) => {
  const fair = total(people) / count;
  return [
    Math.min(Math.floor(fair), Math.ceil(fair * (1 - TOLERANCE))),
    Math.max(Math.ceil(fair), Math.floor(fair * (1 + TOLERANCE))),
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
      y: TOP + d * barOf(state.count),
      width: Math.min(n * widthOfOne(state), 144),
      height: 22,
      rx: 3,
      class: "bar",
      "data-tip": `${show(n)} people in this district
        Target ${show(targetOf(state))}, allowed ${rangeOf(state)}`,
      fill: `var(--c${d})`,
    },
  }));

/** Leaves about as much space around the outer places as between all of them. */
function boxAround(places) {
  const [xs, ys] = [0, 1].map((k) => places.map((p) => p[k]));
  const [x1, y1] = [Math.min(...xs), Math.min(...ys)];
  const [x2, y2] = [Math.max(...xs), Math.max(...ys)];
  const gap = Math.sqrt(((x2 - x1 + 20) * (y2 - y1 + 20)) / places.length) / 2;
  const space = Math.min(gap, 60);
  return [
    Math.max(BOX[0], x1 - space),
    Math.max(BOX[1], y1 - space),
    Math.min(BOX[2], x2 + space),
    Math.min(BOX[3], y2 + space),
  ];
}

/** Whether all areas of a district are connected. */
function isConnected({ beside }, district, d) {
  const own = range(beside.length).filter((c) => district[c] === d);
  return own.length > 0 && reachable(beside, own).size === own.length;
}

export default {
  title: "Districts",
  text: `Click or draw a box, and CP-SAT decides again which district the areas there
    belong to. The bars on the right show the number of people in each district, which
    should be within the gray range.`,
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
    const map = createMap(places, BOX);
    // Two districts could begin in the same area, but not with these distances.
    const all = places.map((at, id) => ({ at, id }));
    const starts = scatter(COUNT, random, BOX, 220).map(
      (point) => nearest(all, point, 1)[0],
    );
    const district = grow(map.beside, starts, random);
    const people = places.map(() => integer(random, 1, 9));
    return {
      ...map,
      people,
      count: COUNT,
      penalty: PENALTY,
      unit: 0.5,
      district,
    };
  },

  hint: `One area per line with the place of its center and its number of people, like
    <code>120,45,7</code>. Everything closer to it than to other centers belongs to the
    area. Add a line like <code># districts: 6</code>. With the first line
    <code>name,lat,lon,people</code>, real places work, too.`,
  format: ({ places, people, count }) =>
    `# districts: ${count}\n${formatPlaces(places, 560, { people })}`,
  read(text) {
    const { places, values, settings, notes } = readPlaces(text, {
      what: "areas",
      example: "120,45,7",
      least: 4,
      most: 300,
      columns: {
        people: {
          a: "a number of people",
          names: "people population inhabitants residents persons demand".split(
            " ",
          ),
          isOptional: true,
          read: numberTo(1e8),
        },
      },
      settings: { districts: numberTo(1e6) },
    });
    const count = settings.districts ?? Math.min(COUNT, places.length >> 1);
    if (count < 2 || count > 8)
      throw new Error("There have to be 2 to 8 districts.");
    if (places.length < 2 * count)
      throw new Error(`${count} districts need at least ${2 * count} areas.`);
    const people = values.map((v) => v.people ?? 1);
    if (!total(people)) throw new Error("Nobody lives in these areas.");
    const at = putOnMap(places, BOX, 560, INSIDE);
    const map = createMap(at, boxAround(at));
    const isOne = reachable(map.beside, range(at.length)).size === at.length;
    if (!isOne || new Set(at.map(String)).size < at.length)
      throw new Error("Some areas are at the same place or too close.");
    if (settings.districts === undefined)
      notes.push(`Without a number of districts, there are ${count}.`);
    // The distances of the map only matter for the picture.
    const instance = {
      ...map,
      people,
      count,
      penalty: Math.max(1, Math.round((PENALTY * 850) / total(people))),
      unit: (4.5 / Math.max(...people)) * shrink(at.length, CELLS),
    };
    return { instance, notes: notes.filter((n) => !n.startsWith("Distances")) };
  },
  start(instance, random) {
    const { places, count, beside } = instance;
    const district = grow(beside, spread(places, count, random), random);
    return { ...instance, district };
  },

  items: ({ places }) => places.map((at, id) => ({ id, at })),
  /** A district without any fixed area would not know where it is. */
  allow({ district, count }, ids) {
    const kept = new Set(ids);
    for (const d of range(count)) {
      const own = range(district.length).filter((c) => district[c] === d);
      if (own.every((c) => kept.has(c)))
        kept.delete(ids.filter((c) => district[c] === d).at(-1));
    }
    return [...kept];
  },
  answer: "the number of a district for every area, all of them connected",
  isValid: (state, district) =>
    isListOf(district, state.places.length, (d) => isIndex(d, state.count)) &&
    range(state.count).every((d) => isConnected(state, district, d)),

  cost: (state) => border(state) + state.penalty * unfair(state),
  numbers: (state) => ({
    "Length of borders": show(border(state)),
    "People too many or few": show(unfair(state)),
    "Target per district": `${show(targetOf(state))} (${rangeOf(state)})`,
  }),

  pieces(state) {
    const { places, cells, edges, people, district, unit } = state;
    const [low, high] = limits(state);
    const least = shrink(places.length, CELLS);
    const scale = widthOfOne(state);
    const counts = sizes(state);
    const label = (key, x, y, text, cls = "left quiet") => ({
      key,
      tag: "text",
      attrs: { x, y, class: cls },
      text,
    });
    return [
      label(
        "target",
        BARS,
        12,
        `Target ${short(targetOf(state))}`,
        "left target",
      ),
      {
        key: "range",
        tag: "rect",
        attrs: {
          x: BARS,
          y: 29,
          width: 12,
          height: 18,
          fill: "var(--ink)",
          "fill-opacity": 0.25,
        },
      },
      label("limits", BARS + 20, 38, `${short(low)} to ${short(high)}`),
      ...cells.map(({ corners }, c) => ({
        key: `area-${c}-${district[c]}`,
        tag: "polygon",
        attrs: {
          points: corners.map((p) => p.map((v) => v.toFixed(1))).join(" "),
          class: "area",
          style: `--shade: var(--c${district[c]})`,
          "data-tip": `${show(people[c])} people in this area
            ${show(counts[district[c]])} in its district, target ${show(
              targetOf(state),
            )}`,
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
        attrs: { cx, cy, r: least + people[c] * unit, class: "people" },
        z: 2,
      })),
      ...bars(state, counts),
      ...counts.flatMap((n, d) => {
        const y = TOP + d * barOf(state.count);
        const isFair = n >= low && n <= high;
        return [
          label(
            `count-${d}`,
            BARS,
            y - 13,
            `${show(n)} people`,
            isFair ? "left quiet" : "left wrong",
          ),
          {
            key: `fair-${d}`,
            tag: "rect",
            attrs: {
              x: BARS + low * scale,
              y: y - 3,
              width: Math.max(3, (high - low) * scale),
              height: 28,
              fill: "var(--ink)",
              "fill-opacity": 0.25,
              "pointer-events": "none",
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
    const { edges, beside, people, district, count, penalty } = state;
    const [low, high] = limits(state);
    const pairs = edges.map(({ a, b, length }) => [a, b, length]);
    const target = { low, high, count, penalty };
    return { pairs, beside, people, district, free, ...target };
  },
  apply: (state, district) => ({ ...state, district }),
};
