// A tour that collects as much as possible in limited time. December 2026.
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
    width: (940 * lengthOf(state, edges)) / BUDGET,
    height: 12,
    rx: 3,
    fill: "var(--link)",
    class: "bar",
  },
});
const prize = ({ prizes, tour }) => total(tour, (c) => prizes[c]);

export default {
  title: "Tour with a budget",
  text: `Click or draw a box, and CP-SAT decides which places there to visit and in
    which order. The tour starts and ends at the square and may only be
    ${BUDGET.toLocaleString("en-US")} long. Larger dots are worth more.`,
  task: `Watch the length. Some moves collect nothing, but make room for the next place.`,
  width: 1000,
  height: 590,
  size: { min: 3, max: 18, value: 10 },

  create(random) {
    const places = [[500, 280], ...scatter(75, random, [30, 30, 970, 530], 52)];
    const prizes = places.map((_, i) => (i ? integer(random, 1, 9) : 0));
    let tour = [HOME];
    for (const c of shuffled(range(places.length).slice(1), random))
      if (length({ places }, [...tour, c]) <= BUDGET) tour.push(c);
    return { places, prizes, tour, budget: BUDGET };
  },

  items: ({ places }) => places.map((at, id) => ({ id, at })).slice(1),
  answer: `a list of different places that begins with ${HOME}, and the tour has to be
    at most ${BUDGET} long`,
  isValid: (state, tour) =>
    isListOf(tour, undefined, (c) => isIndex(c, state.places.length)) &&
    tour[0] === HOME &&
    new Set(tour).size === tour.length &&
    length(state, tour) <= BUDGET,

  cost: (state) => -prize(state) + length(state, state.tour) / 1e5,
  numbers: (state) => ({
    Collected: `${prize(state)} / ${total(state.prizes)}`,
    Length: `${length(state, state.tour)} / ${BUDGET}`,
    "Visited places": state.tour.length - 1,
  }),

  pieces(state) {
    const { places, prizes, tour } = state;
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
      ...edgesOf(tour).map(([a, b]) => edge(places, a, b, "var(--link)", HOME)),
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
          r: 4 + 1.3 * prizes[i + 1],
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

  data: (state, free) => ({ ...state, free }),
  apply: (state, tour) => ({ ...state, tour }),
};
