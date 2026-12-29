// Which items to pack, drawn by weight and value. Created in December 2026.
import { formatItems, parseItems } from "../../instances/items.js";
import { shrink } from "../../instances/places.js";
import { integer, isListOf, range, shuffled, total } from "../geometry.js";

const [LEFT, BOTTOM] = [46, 520];
const SCALE = [11, 5.6]; // for one unit of weight and of value
const place = ({ weight, value }, [x, y] = SCALE) => [
  LEFT + weight * x,
  BOTTOM - value * y,
];
/** Uses the whole picture, but does not move everything if one item changes. */
const scaleFor = (weight, value) =>
  weight <= 80 && value < 80 && Math.max(weight, value) > 40
    ? SCALE
    : [880 / weight, 442 / value];
const usualCapacity = (items) =>
  Math.round(total(items, (i) => i.weight) * 0.4);
const packed = ({ items, isIn }) => items.filter((_, i) => isIn[i]);
const weight = (state) => total(packed(state), (item) => item.weight);
const value = (state) => total(packed(state), (item) => item.value);
const show = (n) => n.toLocaleString("en-US");
/** How much of the capacity is used. */
const usedBar = (state) => ({
  key: "used",
  tag: "rect",
  attrs: {
    x: LEFT,
    y: 28,
    width: (900 * weight(state)) / (state.capacity || 1),
    height: 12,
    rx: 3,
    fill: "var(--link)",
    class: "bar",
  },
});

export default {
  title: "Knapsack",
  text: `Every dot is an item, further right it is heavier and further up more
    valuable. Filled ones are packed. Click or draw a box, and CP-SAT decides again
    about the items in it, while the others stay where they are. The value never
    gets worse: at worst, the old packing is still the best one.`,
  task: `Improve it with a few moves of your own, then let it run automatically. How far away were you?`,
  width: 1000,
  height: 560,
  size: { min: 2, max: 30, value: 8 },
  most: 80,

  create(random) {
    const items = [];
    while (items.length < 80) {
      const weight = integer(random, 3, 80);
      const value = Math.round(weight * (0.45 + 0.7 * random()) + 8 * random());
      const item = { weight, value };
      const isNear = (o) =>
        Math.hypot(...place(o).map((v, k) => v - place(item)[k])) < 19;
      if (value > 2 && value < 80 && !items.some(isNear)) items.push(item);
    }
    const instance = { items, capacity: usualCapacity(items), scale: SCALE };
    return this.start(instance, random);
  },

  hint: `One item per line with its weight and its value, like <code>12,34</code>, and
    a line like <code># capacity: 90</code>.`,
  format: ({ items, capacity }) =>
    formatItems({
      weights: items.map((item) => item.weight),
      values: items.map((item) => item.value),
      capacity,
    }),
  read(text) {
    const { weights, values, capacity } = parseItems(text, 1000);
    const items = weights.map((weight, i) => ({ weight, value: values[i] }));
    const scale = scaleFor(Math.max(1, ...weights), Math.max(1, ...values));
    const instance = {
      items,
      capacity: capacity ?? usualCapacity(items),
      scale,
    };
    const note = "Without a capacity, 40 % of the weight can be packed.";
    return { instance, notes: capacity === undefined ? [note] : [] };
  },
  /** Packs items in a random order. */
  start(instance, random) {
    const { items, capacity } = instance;
    const isIn = items.map(() => false);
    let left = capacity;
    for (const i of shuffled(range(items.length), random))
      if (items[i].weight <= left) {
        isIn[i] = true;
        left -= items[i].weight;
      }
    return { ...instance, isIn };
  },

  items: ({ items, scale }) =>
    items.map((item, id) => ({ id, at: place(item, scale) })),
  answer: "true or false for every item, and together they have to fit",
  isValid: (state, isIn) =>
    isListOf(isIn, state.items.length, (x) => typeof x === "boolean") &&
    weight({ ...state, isIn }) <= state.capacity,

  cost: (state) => -value(state),
  numbers: (state) => ({
    Value: show(value(state)),
    Weight: `${show(weight(state))} / ${show(state.capacity)}`,
  }),

  pieces(state) {
    const radius = 8.5 * shrink(state.items.length, 80);
    const text = (key, x, y, content, cls) => ({
      key,
      tag: "text",
      attrs: { x, y, class: cls },
      text: content,
    });
    const line = (key, x2, y2) => ({
      key,
      tag: "line",
      attrs: { x1: LEFT, y1: BOTTOM, x2, y2, stroke: "var(--slate)" },
    });
    return [
      line("x", 960, BOTTOM),
      line("y", LEFT, 70),
      text("weight", 930, BOTTOM + 20, "Weight", "quiet"),
      text("value", LEFT, 58, "Value", "quiet"),
      text("capacity", LEFT, 13, "Capacity used", "left quiet"),
      {
        key: "room",
        tag: "rect",
        attrs: {
          x: LEFT,
          y: 28,
          width: 900,
          height: 12,
          rx: 3,
          fill: "var(--line)",
        },
      },
      usedBar(state),
      ...state.items.map((item, i) => {
        const at = place(item, state.scale);
        const attrs = { cx: at[0], cy: at[1], r: radius, class: "dot" };
        attrs["data-tip"] = `${state.isIn[i] ? "Packed" : "Not packed"}
          Weight ${show(item.weight)}, value ${show(item.value)}`;
        // The item itself is always there, only the packing breaks.
        return { key: i, tag: "circle", attrs, items: [i], stays: true, at };
      }),
      ...range(state.items.length)
        .filter((i) => state.isIn[i])
        .map((i) => {
          const at = place(state.items[i], state.scale);
          const attrs = { cx: at[0], cy: at[1], r: radius, class: "dot in" };
          return { key: `in-${i}`, tag: "circle", attrs, items: [i], at, z: 2 };
        }),
    ];
  },

  remains: (state, free) => [
    usedBar({
      ...state,
      isIn: state.isIn.map((x, i) => x && !free.includes(i)),
    }),
  ],

  data: ({ items, capacity, isIn }, free) => ({ items, capacity, isIn, free }),
  apply: (state, isIn) => ({ ...state, isIn }),
};
