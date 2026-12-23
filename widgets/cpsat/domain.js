// Sets of integers for variables and linear constraints, created in December
// 2026. A domain is a sorted list of closed intervals without overlaps and does
// not change after its creation.
import { HIGHEST, LOWEST, add, integer, multiply } from "./integers.js";

const compare = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
const larger = (a, b) => (a > b ? a : b);
const smaller = (a, b) => (a < b ? a : b);

function normalize(intervals) {
  const sorted = intervals
    .map(([low, high]) => [integer(low), integer(high)])
    .filter(([low, high]) => low <= high)
    .sort((a, b) => compare(a[0], b[0]));
  const merged = [];
  for (const [low, high] of sorted) {
    const last = merged.at(-1);
    if (last && low <= add(last[1], 1)) last[1] = larger(last[1], high);
    else merged.push([low, high]);
  }
  return merged;
}

export class Domain {
  #intervals;

  /** `new Domain(1, 5)`, `new Domain(3)`, or `new Domain([1, 2, 5, 9])`. */
  constructor(low, high = low) {
    const bounds = low === undefined ? [] : low[Symbol.iterator] && [...low];
    const pairs = bounds ? pairUp(bounds) : [[low, high]];
    this.#intervals = normalize(pairs);
  }
  static allValues() {
    return new Domain(LOWEST, HIGHEST);
  }
  static greaterOrEqual(value) {
    return new Domain(value, HIGHEST);
  }
  static lowerOrEqual(value) {
    return new Domain(LOWEST, value);
  }
  static fromValues(values) {
    return Domain.fromIntervals([...values].map((value) => [value, value]));
  }
  /** Intervals such as `[[1, 2], [5, 9]]`. */
  static fromIntervals(intervals) {
    const bounds = [...intervals].map((interval) => [...interval]);
    // Like in Python, `[3]` is short for `[3, 3]`.
    return new Domain(bounds.flatMap(([low, high = low]) => [low, high]));
  }
  static fromFlatIntervals(bounds) {
    return new Domain([...bounds]);
  }
  /** For example `[1, 2, 5, 9]` for the values 1, 2, and 5 to 9. */
  flattenedIntervals() {
    return this.#intervals.flat();
  }
  isEmpty() {
    return this.#intervals.length === 0;
  }
  min() {
    return this.#intervals[0]?.[0];
  }
  max() {
    return this.#intervals.at(-1)?.[1];
  }
  size() {
    return this.#intervals
      .map(([low, high]) => add(add(high, multiply(low, -1)), 1))
      .reduce(add, 0);
  }
  contains(value) {
    const exact = integer(value);
    return this.#intervals.some(([low, high]) => low <= exact && exact <= high);
  }
  complement() {
    const bounds = [LOWEST];
    for (const [low, high] of this.#intervals)
      bounds.push(add(low, -1), add(high, 1));
    return new Domain([...bounds, HIGHEST]);
  }
  unionWith(other) {
    const bounds = [this, other].flatMap((d) => d.flattenedIntervals());
    return new Domain(bounds);
  }
  intersectionWith(other) {
    const pairs = this.#intervals.flatMap(([low, high]) =>
      other.#intervals.map(([from, to]) => [
        larger(low, from),
        smaller(high, to),
      ]),
    );
    return new Domain(pairs.flat());
  }
  negation() {
    const bounds = this.#intervals.map(([low, high]) => [
      smaller(multiply(high, -1), HIGHEST), // the lowest value has no opposite
      smaller(multiply(low, -1), HIGHEST),
    ]);
    return new Domain(bounds.flat());
  }
  /** All values moved by `offset`; open ends stay open. */
  shiftedBy(offset) {
    const move = (value) =>
      value === LOWEST || value === HIGHEST ? value : add(value, offset);
    return new Domain(this.flattenedIntervals().map(move));
  }
  toString() {
    const parts = this.#intervals.map(([low, high]) =>
      low === high ? `[${low}]` : `[${low}, ${high}]`,
    );
    return parts.join("") || "[]";
  }
}

function pairUp(bounds) {
  if (bounds.length % 2)
    throw new TypeError("A domain needs a lower and an upper bound each.");
  return bounds.flatMap((low, i) => (i % 2 ? [] : [[low, bounds[i + 1]]]));
}
