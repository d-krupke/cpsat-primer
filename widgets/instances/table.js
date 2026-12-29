// Reads tables that spreadsheets and scripts export, created in December 2026.
//
// All examples that take the data of a reader use it. Whatever is not clear leads
// to an error that says what to change: a wrongly read instance would look like a
// right one. To read another kind of data, describe its columns:
//
//   readTable(text, {
//     what: "items", example: "12,34", most: 1000,
//     columns: { weight: { a: "a weight", names: ["weight", "w"], read: integer(99) } },
//     settings: { capacity: integer(999) },   // lines like "# capacity: 90"
//   });
const show = (n) => n.toLocaleString("en-US");
const oneLine = (text) => text.replace(/\s+/g, " ");
const and = (list) =>
  list.length < 2
    ? list.join("")
    : `${list.slice(0, -1).join(", ")} and ${list.at(-1)}`;

/** Lines that are neither empty nor remarks, as `{ line, cells }`; the values of `settings`. */
export function readRows(text, settings = {}) {
  const patterns = Object.keys(settings).map((name) => [
    name,
    new RegExp(
      `^(#\\s*)?"?${name}"?(?:\\s*[:=,;\\t]\\s*|\\s+(?=\\d))([^,;\\t]+?)[,;\\s]*$`,
      "i",
    ),
  ]);
  const given = {};
  const rows = [];
  text
    .replace(/^\uFEFF/, "")
    .split(/\r\n|\r|\n/)
    .forEach((raw, i) => {
      const [line, content] = [i + 1, raw.trim()];
      for (const [name, pattern] of patterns) {
        const match = content.match(pattern);
        if (!match) continue;
        given[name] = settings[name](match[2], `Line ${line}: the ${name}`);
        return;
      }
      if (/[^,;\s]/.test(content) && !/^"?#/.test(content))
        rows.push({ line, content: raw });
    });
  const first = rows[0]?.content ?? "";
  const separator = [";", "\t", ","].find((s) => first.includes(s));
  return {
    settings: given,
    rows: rows.map(({ line, content }) => ({
      line,
      cells: split(content, separator),
      isDecimalComma: separator !== undefined && separator !== ",",
    })),
  };
}

/**
 * One object per row with the values of the columns, and the `settings` that are
 * given. `columns` can also be a function of the names in the header (or of nothing),
 * `check(row, count)` looks at the first row of a table without a header.
 */
export function readTable(text, description) {
  const { what, example, most, check } = description;
  const { rows, settings } = readRows(text, description.settings);
  if (!rows.length)
    throw new Error(
      `There are no ${what}. Write one per line, like ${example}.`,
    );
  const names = isData(rows[0]) ? undefined : headerNames(rows[0]);
  const columns =
    typeof description.columns === "function"
      ? description.columns(names)
      : description.columns;
  const positions = names
    ? byName(rows[0], names, columns)
    : byOrder(rows[0], columns, () => check?.(rows[0], rows.length));
  if (names) rows.shift();
  if (!rows.length) throw new Error(`There are no ${what} below the header.`);
  if (rows.length > most)
    throw new Error(
      `These are ${show(rows.length)} ${what}, but at most ${show(
        most,
      )} are possible here.`,
    );
  const items = rows.map(({ cells, line, isDecimalComma }) =>
    Object.fromEntries(
      Object.entries(positions).map(([name, i]) => [
        name,
        columns[name].read(
          cells[i] ?? "",
          `Line ${line}: the ${name}`,
          isDecimalComma,
        ),
      ]),
    ),
  );
  return { items, settings, lines: rows.map(({ line }) => line) };
}

const isData = ({ cells }) => cells.some((cell) => /^[-+]?[\d.]/.test(cell));
const headerNames = ({ cells }) =>
  cells.map((cell) =>
    cell
      .toLowerCase()
      .replace(/[([].*/, "") // a unit
      .replace(/^item(?=[^a-z])|[^a-z]/g, ""),
  );

function byOrder({ cells, line }, columns, check) {
  const all = Object.keys(columns).filter((name) => !columns[name].isText);
  const needed = all.filter((name) => !columns[name].isOptional);
  if (cells.length !== needed.length && cells.length !== all.length)
    throw new Error(
      `Line ${line}: expected ${and(
        needed.map((name) => columns[name].a),
      )}, but found ${
        cells.length === 1 ? "one column" : `${cells.length} columns`
      }. For other columns, start with a line of names like ${all.join(",")}.`,
    );
  check();
  return Object.fromEntries(
    all.slice(0, cells.length).map((name, i) => [name, i]),
  );
}

function byName({ cells, line }, found, columns) {
  const positions = {};
  for (const [name, { names, isOptional }] of Object.entries(columns)) {
    // The first of its names that is there counts.
    const match = names.find((other) => found.includes(other));
    if (match) positions[name] = found.indexOf(match);
    else if (!isOptional)
      throw new Error(
        `Line ${line}: no column is called "${name}". Found: ${cells.join(
          ", ",
        )}.`,
      );
  }
  return positions;
}

/** The cells of a line, where quoted ones may contain the separator. */
function split(line, separator) {
  if (!separator) return line.trim().split(/\s+/).map(unquote);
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

/** Reads whole numbers from 0 to `max`; `where` is the start of an error. */
export const integer = (max) => (cell, where) => {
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
        ? oneLine(`${where} ${cell} is not a whole number, but CP-SAT only works with
          those. Multiply all of them, for example by 100.`)
        : `${where} "${cell.slice(0, 30)}" is not a whole number.`,
    );
  if (Number(cell) > max)
    throw new Error(`${where} ${cell} is larger than ${show(max)}.`);
  return Number(cell);
};

/** Reads any number whose size is at most `max`. */
export const decimal = (max) => (cell, where, isDecimalComma) => {
  if (!cell) throw new Error(`${where} is missing.`);
  const text = isDecimalComma
    ? cell.replace(/^([^.,]*),(\d+)$/, "$1.$2")
    : cell;
  if (!/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(text))
    throw new Error(`${where} "${cell.slice(0, 30)}" is not a number.`);
  if (Math.abs(Number(text)) > max)
    throw new Error(
      `${where} ${cell} is not between -${show(max)} and ${show(max)}.`,
    );
  return Number(text);
};

export const words = (cell) => cell;
