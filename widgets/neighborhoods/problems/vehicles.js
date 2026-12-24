// Vehicles that deliver to customers, created in December 2026.
import {
  formatPlaces,
  putOnMap,
  readPlaces,
  shrink,
} from "../../instances/places.js";
import { integer as numberTo } from "../../instances/table.js";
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
const BOX = [30, 30, 970, 530];
const MESSY = 80; // more customers in a random order are only a mess
const load = ({ demand }, tour) => total(tour, (c) => demand[c]);
const length = ({ places }, tour) =>
  total(edgesOf(tour), ([a, b]) => distance(places[a], places[b]));

export default {
  title: "Delivery routes",
  text: `Click or draw a box, and the customers there are taken off their routes and
    distributed again. Vehicles start at the square and can only deliver a limited
    number of units; larger dots need more.`,
  task: `Click where the routes of several vehicles meet, and then where there is only one. Which moves help more?`,
  width: 1000,
  height: 560,
  size: { min: 2, max: 12, value: 7 },

  create(random) {
    const places = [
      [500, 280],
      ...scatter(COUNT, random, BOX, 60).filter(
        (p) => distance(p, [500, 280]) > 30,
      ),
    ];
    const demand = places.map((_, i) => (i ? integer(random, 1, 9) : 0));
    const instance = {
      places,
      at: places,
      demand,
      capacity: CAPACITY,
      unit: 1,
    };
    return this.start(instance, random);
  },

  hint: `One place per line with the number of units it needs, like
    <code>120,45,7</code>. The first one is where all vehicles start. Add a line like
    <code># capacity: 30</code> for what one vehicle can deliver. With the first line
    <code>name,lat,lon,demand</code>, real places work, too, and so do files of the
    CVRPLIB with <code>EUC_2D</code> distances.`,
  format: ({ at, demand, capacity }) =>
    `# capacity: ${capacity}\n${formatPlaces(at, 560, { demand })}`,
  read(text) {
    const { places, values, settings, notes } = readPlaces(text, {
      what: "places",
      example: "120,45,7",
      least: 2,
      most: 300,
      columns: {
        demand: {
          a: "a demand",
          names: ["demand", "demands", "units", "quantity", "load", "weight"],
          isOptional: true,
          read: numberTo(1e6),
        },
      },
      settings: { capacity: numberTo(1e9) },
    });
    const demand = values.map((v, i) => (i ? v.demand ?? 1 : 0));
    const most = Math.max(1, ...demand);
    const average = total(demand) / (places.length - 1);
    const capacity =
      settings.capacity ?? Math.max(most, Math.ceil(6 * average));
    if (most > capacity)
      throw new Error(
        `One place needs ${most} units, but a vehicle can only deliver ${capacity}.`,
      );
    if (values[0].demand === undefined)
      notes.push("Without a demand, every place needs one unit.");
    if (settings.capacity === undefined)
      notes.push(
        `Without a capacity, a vehicle can deliver ${capacity} units.`,
      );
    if (places.length > MESSY)
      notes.push(
        "As there are many places, the first routes go around the start.",
      );
    const at = putOnMap(places, BOX, 560);
    const unit = (9 / most) * shrink(places.length, 60);
    return { instance: { places, at, demand, capacity, unit }, notes };
  },
  /** Fills one vehicle after the other in a random order, or around the depot. */
  start(instance, random) {
    const { places, demand, capacity } = instance;
    const [x, y] = places[DEPOT];
    const angle = (c) => Math.atan2(places[c][1] - y, places[c][0] - x);
    const order = shuffled(range(places.length).slice(1), random);
    if (places.length > MESSY) order.sort((a, b) => angle(a) - angle(b));
    const tours = [[DEPOT]];
    for (const c of order) {
      if (load({ demand }, tours.at(-1)) + demand[c] > capacity)
        tours.push([DEPOT]);
      tours.at(-1).push(c);
    }
    return {
      ...instance,
      tours: tours.map((tour, color) => ({ tour, color })),
    };
  },

  items: ({ at }) => at.map((place, id) => ({ id, at: place })).slice(1),
  answer: `a list of routes that begin with ${DEPOT}, visit every customer once, and
    deliver at most as many units as a vehicle can`,
  isValid({ places, demand, capacity }, tours) {
    const isTour = (tour) =>
      isListOf(tour, undefined, (c) => isIndex(c, places.length)) &&
      tour[0] === DEPOT &&
      tour.length > 1 &&
      load({ demand }, tour) <= capacity;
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
      "Units per vehicle": state.capacity.toLocaleString("en-US"),
    };
  },

  pieces({ at: places, demand, tours, unit }) {
    const least = 5 * shrink(places.length, 60);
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
          r: least + unit * demand[i + 1],
          class: "dot",
          style: `fill: ${shade(colors.get(i + 1))}`,
        },
        z: 2,
      })),
    ];
  },

  data: ({ places, demand, tours, capacity }, free) => ({
    places,
    demand,
    free,
    capacity,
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
