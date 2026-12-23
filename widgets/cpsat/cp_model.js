// A small modelling interface for the editable examples, created in December 2026.
//
//   import { CpModel, CpSolver, sum, weightedSum } from "cpsat";
//   const model = new CpModel();
//   const x = model.newIntVar(0, 10, "x");
//   const y = model.newBoolVar("y");
//   model.add(sum([x, y.times(3)]).le(12));
//   model.maximize(x.plus(y));
//   const solver = new CpSolver();
//   solver.parameters.logSearchProgress = true;
//   await solver.solve(model); // "OPTIMAL"
//   solver.value(x);
//
// The names are those of or-tools-wasm by Axel Wickman, so that code from the
// website also runs with that npm package. Only linear constraints are here;
// `add...` methods for others belong here once an example needs them.
import { solve } from "./cpsat.mjs";

/** `onSolved` learns about every finished solve, used by `worker.js`. */
export const hooks = { onSolved: undefined };

export class LinearExpr {
  constructor(terms = [], offset = 0) {
    this.terms = new Map();
    this.offset = offset;
    for (const [index, coeff] of terms)
      this.terms.set(index, (this.terms.get(index) ?? 0) + coeff);
  }
  static from(value) {
    if (value instanceof LinearExpr) return value;
    if (Number.isSafeInteger(value)) return new LinearExpr([], value);
    throw new TypeError(`Expected a variable or a whole number, got ${value}.`);
  }
  plus(other, coeff = 1) {
    const { terms, offset } = LinearExpr.from(other).times(coeff);
    return new LinearExpr([...this.terms, ...terms], this.offset + offset);
  }
  minus(other) {
    return this.plus(other, -1);
  }
  times(coeff) {
    if (!Number.isSafeInteger(coeff))
      throw new TypeError(`Coefficients must be whole numbers, got ${coeff}.`);
    const terms = [...this.terms].map(([index, c]) => [index, c * coeff]);
    return new LinearExpr(terms, this.offset * coeff);
  }
  le(other) {
    return this.#compare(other, (n) => [LOWEST, n]);
  }
  ge(other) {
    return this.#compare(other, (n) => [n, HIGHEST]);
  }
  eq(other) {
    return this.#compare(other, (n) => [n, n]);
  }
  #compare(other, domain) {
    const { terms, offset } = this.minus(other);
    // Avoids -0, which JSON would turn into 0 but tests would not.
    const linear = { ...split(terms), domain: domain(0 - offset) };
    return new Comparison(linear);
  }
}

class Comparison {
  constructor(linear) {
    this.linear = linear;
  }
}

const LOWEST = "-9223372036854775808"; // 64 bit do not fit into a number
const HIGHEST = "9223372036854775807";
const split = (terms) => ({
  vars: [...terms.keys()],
  coeffs: [...terms.values()],
});

export function weightedSum(expressions, coeffs) {
  const [items, factors] = [[...expressions], [...coeffs]];
  if (items.length !== factors.length)
    throw new Error("weightedSum needs one coefficient per variable.");
  const parts = items.map((e, i) => LinearExpr.from(e).times(factors[i]));
  return new LinearExpr(
    parts.flatMap(({ terms }) => [...terms]),
    parts.reduce((total, { offset }) => total + offset, 0),
  );
}

export function sum(...expressions) {
  const items = expressions.flatMap((e) =>
    typeof e?.[Symbol.iterator] === "function" ? [...e] : [e],
  );
  return weightedSum(
    items,
    items.map(() => 1),
  );
}

export class CpModel {
  proto = { variables: [], constraints: [] };

  newIntVar(lower, upper, name = "") {
    this.proto.variables.push({ name, domain: [lower, upper] });
    return new LinearExpr([[this.proto.variables.length - 1, 1]]);
  }
  newBoolVar(name) {
    return this.newIntVar(0, 1, name);
  }
  add(comparison) {
    if (!(comparison instanceof Comparison))
      throw new TypeError("add needs a comparison, such as x.le(5).");
    this.proto.constraints.push({ linear: comparison.linear });
  }
  minimize(expression) {
    this.#optimize(LinearExpr.from(expression), 1);
  }
  maximize(expression) {
    // CP-SAT always minimizes; the factor turns it back into a maximum.
    this.#optimize(LinearExpr.from(expression), -1);
  }
  #optimize(expression, sign) {
    const { terms, offset } = expression.times(sign);
    this.proto.objective = { ...split(terms), offset, scaling_factor: sign };
  }
}

export class CpSolver {
  /** SatParameters in camel case, for example `maxTimeInSeconds`. */
  parameters = {};
  logCallback = (line) => console.log(line);
  #response;

  async solve(model) {
    const { logSearchProgress, ...others } = this.parameters;
    const parameters = Object.fromEntries(
      Object.entries(others).map(([name, value]) => [
        name.replace(/[A-Z]/g, (letter) => `_${letter.toLowerCase()}`),
        value,
      ]),
    );
    const onLog = logSearchProgress ? this.logCallback : undefined;
    this.#response = undefined;
    try {
      const response = await solve(model.proto, parameters, onLog);
      // The solver leaves out fields with default values.
      this.#response = { status: "UNKNOWN", ...response };
    } catch (error) {
      if (!(error instanceof WebAssembly.RuntimeError)) throw error;
      throw new Error(
        "CP-SAT could not be loaded or crashed. Check your connection and try again.",
      );
    }
    hooks.onSolved?.(this.#response);
    return this.statusName();
  }
  statusName() {
    return this.#response?.status ?? "UNKNOWN";
  }
  value(expression) {
    const { solution } = this.#solved();
    const { terms, offset } = LinearExpr.from(expression);
    let value = offset;
    for (const [index, coeff] of terms)
      value += coeff * Number(solution[index]);
    return value;
  }
  get objectiveValue() {
    return this.#solved().objective_value ?? 0;
  }
  get wallTime() {
    return this.#response?.wall_time ?? 0;
  }
  #solved() {
    if (!this.#response?.solution)
      throw new Error(
        `There is no solution, the status is ${this.statusName()}.`,
      );
    return this.#response;
  }
}
