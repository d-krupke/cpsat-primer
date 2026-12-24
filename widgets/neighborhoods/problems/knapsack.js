// Which items to pack, drawn by weight and value. Created in December 2026.
import { integer, isListOf, range, shuffled, total } from "../geometry.js";

const [LEFT, BOTTOM] = [46, 520];
const place = ({ weight, value }) => [LEFT + weight * 11, BOTTOM - value * 5.6];
const packed = ({ items, isIn }) => items.filter((_, i) => isIn[i]);
const weight = (state) => total(packed(state), (item) => item.weight);
const value = (state) => total(packed(state), (item) => item.value);
/** How much of the capacity is used. */
const usedBar = (state) => ({
  key: "used",
  tag: "rect",
  attrs: {
    x: LEFT,
    y: 16,
    width: (900 * weight(state)) / state.capacity,
    height: 14,
    rx: 3,
    fill: "var(--link)",
    class: "bar",
  },
});

export default {
  title: "Knapsack",
  text: `Every dot is an item, further right it is heavier and further up more
    valuable. Filled ones are packed. Click or draw a box, and CP-SAT decides again
    about the items in it, while the others stay where they are.`,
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
    const capacity = Math.round(total(items, (i) => i.weight) * 0.4);
    const isIn = items.map(() => false);
    let left = capacity;
    for (const i of shuffled(range(items.length), random))
      if (items[i].weight <= left) {
        isIn[i] = true;
        left -= items[i].weight;
      }
    return { items, capacity, isIn };
  },

  items: ({ items }) => items.map((item, id) => ({ id, at: place(item) })),
  answer: "true or false for every item, and together they have to fit",
  isValid: (state, isIn) =>
    isListOf(isIn, state.items.length, (x) => typeof x === "boolean") &&
    weight({ ...state, isIn }) <= state.capacity,

  cost: (state) => -value(state),
  numbers: (state) => ({
    Value: value(state),
    Weight: `${weight(state)} / ${state.capacity}`,
  }),

  pieces(state) {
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
      text("value", LEFT, 56, "Value", "quiet"),
      {
        key: "room",
        tag: "rect",
        attrs: {
          x: LEFT,
          y: 16,
          width: 900,
          height: 14,
          rx: 3,
          fill: "var(--line)",
        },
      },
      usedBar(state),
      ...state.items.map((item, i) => {
        const at = place(item);
        const cls = state.isIn[i] ? "dot in" : "dot";
        const attrs = { cx: at[0], cy: at[1], r: 8.5, class: cls };
        return {
          key: `${i}-${state.isIn[i]}`,
          tag: "circle",
          attrs,
          items: [i],
          at,
          z: 2,
        };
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
