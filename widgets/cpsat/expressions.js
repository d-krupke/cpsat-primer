// Variables and what can be computed from them, created in December 2026.
//
// JavaScript cannot redefine `+` or `<=`, so there are methods instead:
// `x.plus(y.times(2)).le(5)`. Expressions never change after their creation.
import { Domain } from "./domain.js";
import {
  add,
  fromJson,
  integer,
  isInteger,
  multiply,
  toJson,
} from "./integers.js";

export class LinearExpr {
  /** `terms` maps variables to their coefficients. */
  constructor(terms = new Map(), offset = 0) {
    this.terms = terms;
    this.offset = offset;
  }
  static from(value) {
    if (value instanceof LinearExpr) return value;
    if (typeof value === "bigint" || Number.isFinite(value))
      return new LinearExpr(new Map(), value);
    throw new TypeError(`Expected an expression or a number, got ${value}.`);
  }
  static sum(...expressions) {
    return sum(...expressions);
  }
  static weightedSum(expressions, coeffs) {
    return weightedSum(expressions, coeffs);
  }
  plus(other) {
    return weightedSum([this, other], [1, 1]);
  }
  minus(other) {
    return weightedSum([this, other], [1, -1]);
  }
  times(coeff) {
    return weightedSum([this], [coeff]);
  }
  neg() {
    return this.times(-1);
  }
  le(other) {
    return this.#compare(other, Domain.lowerOrEqual(0));
  }
  lt(other) {
    return this.#compare(other, Domain.lowerOrEqual(-1));
  }
  ge(other) {
    return this.#compare(other, Domain.greaterOrEqual(0));
  }
  gt(other) {
    return this.#compare(other, Domain.greaterOrEqual(1));
  }
  eq(other) {
    return this.#compare(other, new Domain(0));
  }
  ne(other) {
    return this.#compare(other, new Domain(0).complement());
  }
  #compare(other, domain) {
    return new BoundedLinearExpr(this.minus(other), domain);
  }
  /** Fractions are only possible in objectives. */
  isInteger() {
    return [this.offset, ...this.terms.values()].every(isInteger);
  }
  toString() {
    const parts = [...this.terms].map(([variable, coeff]) =>
      coeff === 1 ? `${variable}` : `${coeff} * ${variable}`,
    );
    if (this.offset || !parts.length) parts.push(this.offset);
    return parts.join(" + ").replaceAll("+ -", "- ");
  }
}

/** An expression that has to be in a domain, for `CpModel.add`. */
export class BoundedLinearExpr {
  constructor(expression, domain) {
    this.expression = expression;
    this.domain = domain;
  }
  toString() {
    return `${this.expression} in ${this.domain}`;
  }
}

/** Create variables with a `CpModel`, for example `model.newIntVar(0, 9)`. */
export class IntVar extends LinearExpr {
  #not;

  constructor(model, index) {
    super();
    this.terms.set(this, 1);
    this.model = model;
    this.index = index;
  }
  get proto() {
    return this.model.proto.variables[this.index];
  }
  get name() {
    return this.proto.name ?? "";
  }
  set name(name) {
    this.proto.name = name;
  }
  withName(name) {
    this.name = name;
    return this;
  }
  get domain() {
    return new Domain(this.proto.domain.map(fromJson));
  }
  set domain(domain) {
    this.proto.domain = domain.flattenedIntervals().map(toJson);
  }
  withDomain(domain) {
    this.domain = domain;
    return this;
  }
  isBoolean() {
    const { domain } = this;
    return !domain.isEmpty() && domain.min() >= 0 && domain.max() <= 1;
  }
  /** The opposite of a Boolean variable. */
  not() {
    if (!this.isBoolean())
      throw new TypeError(`${this} is not Boolean and cannot be negated.`);
    return (this.#not ??= new NotBoolVar(this));
  }
  negated() {
    return this.not();
  }
  toString() {
    return this.name || `x${this.index}`;
  }
}

export class NotBoolVar extends LinearExpr {
  constructor(variable) {
    super(new Map([[variable, -1]]), 1);
    this.variable = variable;
    this.model = variable.model;
    this.index = -variable.index - 1; // how CP-SAT writes "not"
  }
  get name() {
    return `not(${this.variable})`;
  }
  not() {
    return this.variable;
  }
  negated() {
    return this.variable;
  }
  toString() {
    return this.name;
  }
}

export function weightedSum(expressions, coeffs) {
  const [items, factors] = [[...expressions], [...coeffs]];
  if (items.length !== factors.length)
    throw new Error("weightedSum needs one coefficient per variable.");
  const terms = new Map();
  let offset = 0;
  items.forEach((item, i) => {
    const expression = LinearExpr.from(item);
    const factor = factors[i];
    if (typeof factor !== "bigint" && !Number.isFinite(factor))
      throw new TypeError(`Coefficients must be numbers, got ${factor}.`);
    for (const [variable, coeff] of expression.terms)
      terms.set(
        variable,
        add(terms.get(variable) ?? 0, multiply(coeff, factor)),
      );
    offset = add(offset, multiply(expression.offset, factor));
  });
  for (const [variable, coeff] of terms) if (!coeff) terms.delete(variable);
  return new LinearExpr(terms, offset);
}

export function sum(...expressions) {
  const items = expressions.flatMap((item) =>
    isIterable(item) ? [...item] : [item],
  );
  return weightedSum(
    items,
    items.map(() => 1),
  );
}

export const isIterable = (value) =>
  typeof value?.[Symbol.iterator] === "function";

/** The variables and coefficients of an integer expression for the model. */
export function splitTerms(expression) {
  if (!expression.isInteger())
    throw new TypeError(
      `Only objectives can have fractions, everything else needs whole numbers: ${expression}`,
    );
  return {
    vars: [...expression.terms.keys()].map(({ index }) => index),
    coeffs: [...expression.terms.values()].map(toJson),
    offset: toJson(integer(expression.offset)),
  };
}
