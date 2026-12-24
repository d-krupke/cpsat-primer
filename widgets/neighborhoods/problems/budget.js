// A tour that collects as much as possible in limited time. December 2026.
import {
  formatPlaces,
  putOnMap,
  readPlaces,
  shrink,
  size,
} from "../../instances/places.js";
import { decimal, integer as numberTo } from "../../instances/table.js";
import {
  distance,
  integer,
  isIndex,
  isListOf,
  range,
  scatter,
  shuffled,
  total,
} from "../geometry.js";
import { edge, edgesOf } from "./routes.js";

const HOME = 0;
const BUDGET = 2400;
const BOX = [30, 30, 970, 530];
const lengthOf = ({ places }, edges) =>
  total(edges, ([a, b]) => distance(places[a], places[b]));
const length = (state, tour) => lengthOf(state, edgesOf(tour));
/** How much of the budget these connections use. */
const usedBar = (state, edges) => ({
  key: "used",
  tag: "rect",
  attrs: {
    x: 30,
    y: 564,
    width: (940 * lengthOf(state, edges)) / (state.budget || 1),
    height: 12,
    rx: 3,
    fill: "var(--link)",
    class: "bar",
  },
});
const show = (n) => n.toLocaleString("en-US");
const prize = ({ prizes, tour }) => total(tour, (c) => prizes[c]);

export default {
  title: "Tour with a budget",
  text: `Click or draw a box, and CP-SAT decides which places there to visit and in
    which order. The tour starts and ends at the square, and the bar shows how much
    of the allowed length it uses. Larger dots are worth more.`,
  task: `Watch the length. Some moves collect nothing, but make room for the next place.`,
  width: 1000,
  height: 590,
  size: { min: 3, max: 18, value: 10 },

  create(random) {
    const places = [[500, 280], ...scatter(75, random, BOX, 52)];
    const prizes = places.map((_, i) => (i ? integer(random, 1, 9) : 0));
    const instance = { places, at: places, prizes, budget: BUDGET, unit: 1.3 };
    return this.start(instance, random);
  },

  hint: `One place per line with what it is worth, like <code>120,45,7</code>. The first
    one is where the tour starts. Add a line like <code># length: 2400</code> for the
    longest allowed tour. With the first line <code>name,lat,lon,prize</code>, real
    places work, too, and so do files of the OPLib with <code>EUC_2D</code> distances.`,
  format: ({ at, prizes, budget }) =>
    `# length: ${budget}\n${formatPlaces(at, 560, { prize: prizes })}`,
  read(text) {
    const { places, values, settings, notes, factor } = readPlaces(text, {
      what: "places",
      example: "120,45,7",
      least: 2,
      most: 300,
      columns: {
        prize: {
          a: "a prize",
          names: "prize prizes score scores value values profit worth".split(
            " ",
          ),
          isOptional: true,
          read: numberTo(1e6),
        },
      },
      settings: { length: decimal(1e9) },
    });
    const prizes = values.map((v, i) => (i ? v.prize ?? 1 : 0));
    // The length is in the same unit as the coordinates in the text.
    const isGiven = settings.length !== undefined;
    const budget = Math.round(
      isGiven ? settings.length * factor : 2.4 * size(places),
    );
    if (budget * total(prizes) > 1e14 || budget > 1e6)
      throw new Error(
        "The length and the prizes are too large. Use larger units, like kilometers.",
      );
    if (places.slice(1).every((p) => 2 * distance(places[HOME], p) > budget))
      throw new Error(
        `With a length of ${budget}, no place can be reached from the first one.`,
      );
    if (values[0].prize === undefined)
      notes.push("Without a prize, every place is worth the same.");
    if (!isGiven)
      notes.push(`Without a given length, the tour can be ${budget} long.`);
    const at = putOnMap(places, BOX, 560);
    const unit = (11.7 / Math.max(1, ...prizes)) * shrink(places.length, 80);
    return { instance: { places, at, prizes, budget, unit }, notes };
  },
  /** Adds places in a random order as long as the tour is short enough. */
  start(instance, random) {
    const { places, budget } = instance;
    let tour = [HOME];
    for (const c of shuffled(range(places.length).slice(1), random))
      if (length({ places }, [...tour, c]) <= budget) tour.push(c);
    return { ...instance, tour };
  },

  items: ({ at }) => at.map((place, id) => ({ id, at: place })).slice(1),
  answer: `a list of different places that begins with ${HOME}, and the tour may
    not be too long`,
  isValid: (state, tour) =>
    isListOf(tour, undefined, (c) => isIndex(c, state.places.length)) &&
    tour[0] === HOME &&
    new Set(tour).size === tour.length &&
    length(state, tour) <= state.budget,

  cost: (state) =>
    -prize(state) + length(state, state.tour) / (state.budget + 1),
  numbers: (state) => ({
    Collected: `${show(prize(state))} / ${show(total(state.prizes))}`,
    Length: `${show(length(state, state.tour))} / ${show(state.budget)}`,
    "Visited places": state.tour.length - 1,
  }),

  pieces(state) {
    const { at: places, prizes, tour, unit } = state;
    const least = 4 * shrink(places.length, 80);
    const [x, y] = places[HOME];
    return [
      {
        key: "room",
        tag: "rect",
        attrs: {
          x: 30,
          y: 564,
          width: 940,
          height: 12,
          rx: 3,
          fill: "var(--line)",
        },
      },
      usedBar(state, edgesOf(tour)),
      // There and back again is the same line.
      ...edgesOf(tour)
        .slice(0, tour.length === 2 ? 1 : undefined)
        .map(([a, b]) => edge(places, a, b, "var(--link)", HOME)),
      {
        key: "home",
        tag: "rect",
        attrs: { x: x - 11, y: y - 11, width: 22, height: 22, class: "home" },
        z: 2,
      },
      ...places.slice(1).map((at, i) => {
        const isIn = tour.includes(i + 1);
        const attrs = {
          cx: at[0],
          cy: at[1],
          r: least + unit * prizes[i + 1],
          class: isIn ? "dot in" : "dot",
        };
        return {
          key: `place-${i + 1}-${isIn}`,
          tag: "circle",
          attrs,
          items: [i + 1],
          at,
          z: 2,
        };
      }),
    ];
  },

  remains: (state, free) => [
    usedBar(
      state,
      edgesOf(state.tour).filter((ends) => !ends.some((c) => free.includes(c))),
    ),
  ],

  data: ({ places, prizes, tour, budget }, free) => ({
    places,
    prizes,
    tour,
    budget,
    free,
  }),
  apply: (state, tour) => ({ ...state, tour }),
};
