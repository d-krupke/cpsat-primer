// Reads and writes items as text, created in December 2026. What a table may look
// like is described in `../instances/table.js`.
import { integer, readTable } from "../instances/table.js";
import { MAX_CAPACITY, MAX_ITEMS, MAX_NUMBER } from "./instance.js";

const ITEMS = {
  what: "items",
  example: "12,34",
  most: MAX_ITEMS,
  columns: {
    weight: {
      a: "a weight",
      names: ["weight", "weights", "w", "size", "sizes"],
      read: integer(MAX_NUMBER),
    },
    value: {
      a: "a value",
      names: "value values v profit profits p benefit price".split(" "),
      read: integer(MAX_NUMBER),
    },
  },
  settings: { capacity: integer(MAX_CAPACITY) },
  /** Common in benchmarks, where the value also comes before the weight. */
  check({ cells, line }, count) {
    if (count > 5 && Number(cells[0]) === count - 1)
      throw new Error(
        `Line ${line} looks like the number of items and the capacity. Replace
        it by the line "# capacity: ${cells[1]}" and a line that names the
        columns, like weight,value or value,weight.`.replace(/\s+/g, " "),
      );
  },
};

export function formatItems({ weights, values, capacity }) {
  const lines = weights.map((weight, i) => `${weight},${values[i]}`);
  return `# capacity: ${capacity}\nweight,value\n${lines.join("\n")}\n`;
}

/** The instance in `text`; its `capacity` is `undefined` if none is given. */
export function parseItems(text) {
  const { items, settings } = readTable(text, ITEMS);
  return {
    weights: items.map(({ weight }) => weight),
    values: items.map(({ value }) => value),
    capacity: settings.capacity,
  };
}
