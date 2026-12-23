// Reads and writes items as text, created in December 2026.
// `parseItems` accepts what spreadsheets and scripts usually export, and
// otherwise throws an error that tells the reader what to change. It never
// guesses silently: a wrongly read instance would look like a right one.
import { MAX_CAPACITY, MAX_ITEMS, MAX_NUMBER } from "./instance.js";

// The first name that is among the columns counts.
const NAMES = {
  weight: ["weight", "weights", "w", "size", "sizes"],
  value: ["value", "values", "v", "profit", "profits", "p", "benefit", "price"],
};
const CAPACITY =
  /^(#\s*)?"?capacity"?(?:\s*[:=,;\t]\s*|\s+(?=\d))([^,;\t]+?)[,;\s]*$/i;
const show = (n) => n.toLocaleString("en-US");

export function formatItems({ weights, values, capacity }) {
  const lines = weights.map((weight, i) => `${weight},${values[i]}`);
  return `# capacity: ${capacity}\nweight,value\n${lines.join("\n")}\n`;
}

/** The instance in `text`; its `capacity` is `undefined` if none is given. */
export function parseItems(text) {
  let capacity;
  const rows = [];
  text
    .replace(/^\uFEFF/, "")
    .split(/\r\n|\r|\n/)
    .forEach((line, i) => {
      const content = line.trim();
      const given = content.match(CAPACITY);
      if (given) capacity = number(given[2], "capacity", i + 1, MAX_CAPACITY);
      else if (/[^,;\s]/.test(content) && !/^"?#/.test(content))
        rows.push({ line: i + 1, content });
    });
  if (!rows.length)
    throw new Error("There are no items. Write one per line, like 12,34.");
  const separator = [";", "\t", ","].find((s) => rows[0].content.includes(s));
  for (const row of rows) row.cells = split(row.content, separator);
  const columns = readHeader(rows);
  if (rows.length > MAX_ITEMS)
    throw new Error(
      `These are ${show(rows.length)} items, but at most ${show(
        MAX_ITEMS,
      )} are possible here.`,
    );
  const read = (name) =>
    rows.map(({ cells, line }) =>
      number(cells[columns[name]] ?? "", name, line, MAX_NUMBER),
    );
  return { weights: read("weight"), values: read("value"), capacity };
}

/** The positions of both columns. Removes the header from `rows`. */
function readHeader(rows) {
  const { cells, line } = rows[0];
  if (cells.some((cell) => /^[-+]?[\d.]/.test(cell))) {
    if (cells.length !== 2)
      throw new Error(
        `Line ${line}: expected a weight and a value, but found ${
          cells.length === 1 ? "one column" : `${cells.length} columns`
        }. For other columns, start with a line of names like weight,value.`,
      );
    // Common in benchmarks, where the value also comes before the weight.
    if (rows.length > 5 && Number(cells[0]) === rows.length - 1)
      throw new Error(
        `Line ${line} looks like the number of items and the capacity. Replace
        it by the line "# capacity: ${cells[1]}" and a line that names the
        columns, like weight,value or value,weight.`.replace(/\s+/g, " "),
      );
    return { weight: 0, value: 1 };
  }
  const found = cells.map((cell) =>
    cell
      .toLowerCase()
      .replace(/[([].*/, "") // a unit
      .replace(/^item(?=[^a-z])|[^a-z]/g, ""),
  );
  const columns = {};
  for (const [name, accepted] of Object.entries(NAMES)) {
    const match = accepted.find((other) => found.includes(other));
    if (!match)
      throw new Error(
        `Line ${line}: no column is called "${name}". Found: ${cells.join(
          ", ",
        )}.`,
      );
    columns[name] = found.indexOf(match);
  }
  rows.shift();
  if (!rows.length) throw new Error("There are no items below the header.");
  return columns;
}

/** The cells of a line, where quoted ones may contain the separator. */
function split(line, separator) {
  if (!separator) return line.split(/\s+/).map(unquote);
  const cells = [""];
  let quoted = false;
  for (const character of line) {
    if (character === '"') quoted = !quoted;
    if (character === separator && !quoted) cells.push("");
    else cells[cells.length - 1] += character;
  }
  return cells.map(unquote);
}

const unquote = (cell) =>
  cell
    .trim()
    .replace(/^"(.*)"$/, "$1")
    .trim();

function number(cell, name, line, max) {
  const where = `Line ${line}: the ${name}`;
  if (!cell) throw new Error(`${where} is missing.`);
  if (/^-\d/.test(cell)) throw new Error(`${where} ${cell} is negative.`);
  if (/^\+?\d{1,3}([.,]\d{3})+$/.test(cell))
    throw new Error(
      `${where} ${cell} is ambiguous. Write it without a thousands separator.`,
    );
  // Other programs like to write whole numbers as 12.0.
  if (!/^\+?\d+(\.0{0,2})?$/.test(cell))
    throw new Error(
      /^\+?\d*[.,]\d+$/.test(cell)
        ? `${where} ${cell} is not a whole number, but CP-SAT only works with
          those. Multiply all of them, for example by 100.`.replace(/\s+/g, " ")
        : `${where} "${cell.slice(0, 30)}" is not a whole number.`,
    );
  if (Number(cell) > max)
    throw new Error(`${where} ${cell} is larger than ${show(max)}.`);
  return Number(cell);
}
