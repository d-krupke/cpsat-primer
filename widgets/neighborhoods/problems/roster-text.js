// The people, days, and wishes of a roster as a table, created in December 2026.
import { integer, readRows } from "../../instances/table.js";

export const SHIFT_NAMES = ["Early", "Late", "Night"];
const [PEOPLE, DAYS] = [
  [2, 30],
  [7, 28],
];
const [WISH, NONE] = [/^(x|1|yes|free|wish)$/i, /^(|0|-|no)$/i];
const isBetween = (n, [least, most]) => n >= least && n <= most;

export function formatRoster({ names, days, demand, wishes }) {
  const isWish = new Set(wishes.map(String));
  return [
    ["name", ...days],
    ...names.map((name, p) => [
      name,
      ...days.map((_, d) => (isWish.has(`${p},${d}`) ? "x" : "")),
    ]),
    ...SHIFT_NAMES.map((name, i) => [
      name.toLowerCase(),
      ...demand.map((day) => day[i + 1]),
    ]),
  ]
    .map((cells) => `${cells.join()}\n`)
    .join("");
}

/** `{ names, days, demand, wishes }`; throws what is wrong with the text. */
export function readRoster(text) {
  const { rows } = readRows(text);
  if (rows.length < 2)
    throw new Error(
      "There are no people. Write one per line, like Ada,,x,,x,,,",
    );
  const [header, ...lines] = rows;
  const days = header.cells.slice(1);
  while (days.at(-1) === "") days.pop(); // spreadsheets like to add empty columns
  if (!isBetween(days.length, DAYS))
    throw new Error(
      `Line ${header.line}: found ${days.length} days, but ${DAYS.join(
        " to ",
      )} are possible. The first line needs a column for the names and one for every day.`,
    );
  const names = [];
  const wishes = [];
  const needed = {};
  for (const { line, cells } of lines) {
    const [name, ...marks] = cells;
    if (marks.slice(days.length).some(Boolean))
      throw new Error(`Line ${line}: there are more columns than days.`);
    const shift = SHIFT_NAMES.findIndex(
      (s) => s.toLowerCase() === name.toLowerCase(),
    );
    const where = (d) =>
      `Line ${line}: the number for ${days[d] || `day ${d + 1}`}`;
    if (shift >= 0) {
      needed[shift] = days.map((_, d) => integer(99)(marks[d] ?? "", where(d)));
      continue;
    }
    days.forEach((day, d) => {
      const mark = marks[d] ?? "";
      if (WISH.test(mark)) wishes.push([names.length, d]);
      else if (!NONE.test(mark))
        throw new Error(
          `Line ${line}: "${mark.slice(0, 20)}" for ${
            day || `day ${d + 1}`
          } is not clear. Write x for a wish, or nothing.`,
        );
    });
    names.push(name);
  }
  SHIFT_NAMES.forEach((name, i) => {
    if (!needed[i])
      throw new Error(
        `A line "${name.toLowerCase()}" with the number of people for every day is missing.`,
      );
  });
  if (!isBetween(names.length, PEOPLE))
    throw new Error(
      `These are ${names.length} people, but ${PEOPLE.join(
        " to ",
      )} are possible.`,
    );
  const demand = days.map((_, d) => [
    0,
    needed[0][d],
    needed[1][d],
    needed[2][d],
  ]);
  return { names, days, demand, wishes };
}
