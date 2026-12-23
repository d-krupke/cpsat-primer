// What a chart needs to know about a solved model, created in December 2026.
//
//   const { circuits, schedules, packings } = findStructure(proto, solution);
//
// It reads the model and not the code, so charts still fit after readers have
// changed the code. Everything is small plain data; models with more than `MANY`
// parts are left out, because nobody could recognize anything.
import { fromJson } from "./integers.js";

const MANY = 1000;

export function findStructure(proto, solution) {
  const found = { circuits: [], schedules: [], packings: [] };
  const { variables = [], constraints = [] } = proto;
  if (!solution?.length) return found;
  const all = (kind) => constraints.map((c) => c[kind]).filter(Boolean);
  const value = (variable) => Number(fromJson(solution[variable]));
  const isTrue = (literal) =>
    literal >= 0 ? value(literal) === 1 : value(-literal - 1) === 0;
  const evaluate = ({ vars = [], coeffs = [], offset = 0 }) =>
    vars.reduce((sum, v, i) => sum + value(v) * Number(coeffs[i]), +offset);
  const interval = (index) => {
    const { interval, enforcement_literal = [] } = constraints[index];
    const [start, size] = [interval.start, interval.size].map(evaluate);
    return { start, size, isPresent: enforcement_literal.every(isTrue) };
  };

  const costs = costsOf(proto.objective);
  for (const { tails, heads, literals } of all("circuit")) {
    if (tails.length > MANY) continue;
    found.circuits.push(
      tails.map((from, i) => ({
        from,
        to: heads[i],
        cost: costs.get(literals[i]) ?? null,
        isUsed: isTrue(literals[i]),
      })),
    );
  }

  const machines = all("no_overlap").map((c) => c.intervals ?? []);
  if (machines.length && machines.flat().length <= MANY)
    found.schedules = machines.map((intervals) => {
      const names = intervals.map((index) => constraints[index].name ?? "");
      return {
        name: commonEnd(names).replace(/^_(in_|on_|at_)?/, ""),
        bars: intervals.map((index) => {
          const { start } = constraints[index].interval;
          const variable = variables[start.vars?.[0]];
          const shift = Number(start.offset ?? 0);
          const isPlain = variable && Number(start.coeffs[0]) === 1;
          return {
            ...interval(index),
            task: variable?.name || constraints[index].name || String(index),
            starts: isPlain ? pairs(variable.domain, shift) : [],
          };
        }),
      };
    });

  for (const { x_intervals = [], y_intervals = [] } of all("no_overlap_2d")) {
    if (x_intervals.length > MANY) continue;
    const furthest = (intervals) =>
      Math.max(
        ...intervals.map((index) =>
          highest(constraints[index].interval.end, variables),
        ),
      );
    found.packings.push({
      width: furthest(x_intervals),
      height: furthest(y_intervals),
      boxes: x_intervals.map((index, i) => {
        const [x, y] = [interval(index), interval(y_intervals[i])];
        return {
          x: x.start,
          y: y.start,
          width: x.size,
          height: y.size,
          isPacked: x.isPresent && y.isPresent,
        };
      }),
    });
  }
  return found;
}

function costsOf({ vars = [], coeffs = [], scaling_factor = 1 } = {}) {
  // Maximized objectives are stored as minimized ones with a factor of -1.
  const factor = scaling_factor || 1;
  return new Map(vars.map((v, i) => [v, Number(coeffs[i]) * factor]));
}

/** The largest value that an expression may have. */
function highest({ vars = [], coeffs = [], offset = 0 }, variables) {
  return vars.reduce((sum, v, i) => {
    const { domain } = variables[v];
    const ends = [domain[0], domain.at(-1)].map((n) => Number(n) * coeffs[i]);
    return sum + Math.max(...ends);
  }, Number(offset));
}

const pairs = (domain, shift) =>
  Array.from({ length: domain.length / 2 }, (_, i) => [
    Number(domain[2 * i]) + shift,
    Number(domain[2 * i + 1]) + shift,
  ]);

/** What all of several names end with, starting at an underscore. */
function commonEnd(names) {
  if (names.length < 2) return "";
  let end = names[0];
  for (const name of names) while (!name.endsWith(end)) end = end.slice(1);
  return end.includes("_") ? end.slice(end.indexOf("_")) : "";
}

/** Names without what all of them start with, up to an underscore. */
export function shortNames(names) {
  if (names.length < 2) return names;
  let start = names[0];
  for (const name of names)
    while (!name.startsWith(start)) start = start.slice(0, -1);
  return names.map((name) => name.slice(start.lastIndexOf("_") + 1));
}
