// Vehicles that deliver to customers, created in December 2026.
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

const CAPACITY = 30;
const COUNT = 42;
const DEPOT = 0;
const load = ({ demand }, tour) => total(tour, (c) => demand[c]);
const length = ({ places }, tour) =>
  total(edgesOf(tour), ([a, b]) => distance(places[a], places[b]));

export default {
  title: "Delivery routes",
  text: `Click or draw a box, and the customers there are taken off their routes and
    distributed again. Vehicles start at the square and may deliver ${CAPACITY}
    units each; larger dots need more.`,
  task: `Click where the routes of several vehicles meet, and then where there is only one. Which moves help more?`,
  width: 1000,
  height: 560,
  size: { min: 2, max: 12, value: 7 },

  create(random) {
    const places = [
      [500, 280],
      ...scatter(COUNT, random, [30, 30, 970, 530], 60).filter(
        (p) => distance(p, [500, 280]) > 30,
      ),
    ];
    const demand = places.map((_, i) => (i ? integer(random, 1, 9) : 0));
    const tours = [[DEPOT]];
    for (const c of shuffled(range(places.length).slice(1), random)) {
      if (load({ demand }, tours.at(-1)) + demand[c] > CAPACITY)
        tours.push([DEPOT]);
      tours.at(-1).push(c);
    }
    return {
      places,
      demand,
      tours: tours.map((tour, color) => ({ tour, color })),
    };
  },

  items: ({ places }) => places.map((at, id) => ({ id, at })).slice(1),
  answer: `a list of routes that begin with ${DEPOT}, visit every customer once, and
    deliver at most ${CAPACITY} units each`,
  isValid({ places, demand }, tours) {
    const isTour = (tour) =>
      isListOf(tour, undefined, (c) => isIndex(c, places.length)) &&
      tour[0] === DEPOT &&
      tour.length > 1 &&
      load({ demand }, tour) <= CAPACITY;
    if (!isListOf(tours, undefined, isTour)) return false;
    const visited = tours.flatMap((tour) => tour.slice(1));
    const count = places.length - 1;
    return (
      visited.length === count &&
      new Set(visited).size === count &&
      !visited.includes(DEPOT)
    );
  },

  cost: (state) => total(state.tours, ({ tour }) => length(state, tour)),
  numbers(state) {
    return {
      Length: this.cost(state).toLocaleString("en-US"),
      Vehicles: state.tours.length,
    };
  },

  pieces({ places, demand, tours }) {
    const [x, y] = places[DEPOT];
    const shade = (color) => `var(--c${color % 8})`;
    const colors = new Map(
      tours.flatMap(({ tour, color }) => tour.map((c) => [c, color])),
    );
    return [
      ...tours.flatMap(({ tour, color }) =>
        edgesOf(tour)
          .slice(0, tour.length === 2 ? 1 : undefined)
          .map(([a, b]) => edge(places, a, b, shade(color), DEPOT)),
      ),
      {
        key: "home",
        tag: "rect",
        attrs: { x: x - 11, y: y - 11, width: 22, height: 22, class: "home" },
        z: 2,
      },
      ...places.slice(1).map(([cx, cy], i) => ({
        key: `place-${i + 1}`,
        tag: "circle",
        attrs: {
          cx,
          cy,
          r: 5 + demand[i + 1],
          class: "dot",
          style: `fill: ${shade(colors.get(i + 1))}`,
        },
        z: 2,
      })),
    ];
  },

  data: ({ places, demand, tours }, free) => ({
    places,
    demand,
    free,
    capacity: CAPACITY,
    tours: tours.map(({ tour }) => tour),
  }),

  /** A route keeps its color as long as it keeps most of its customers. */
  apply(state, answer) {
    const left = [...answer];
    const tours = [];
    for (const { tour, color } of state.tours) {
      const common = (other) =>
        other.filter((c) => c && tour.includes(c)).length;
      left.sort((a, b) => common(b) - common(a));
      if (left.length && common(left[0]))
        tours.push({ tour: left.shift(), color });
    }
    for (const tour of left) {
      const isUnused = (c) => tours.every(({ color }) => color !== c);
      tours.push({ tour, color: range(99).find(isUnused) });
    }
    return { ...state, tours };
  },
};
