// The knapsack problem without any user interface, created in December 2026.
// An instance is { weights, values, capacity }, a packing a Set of item numbers.
export const MAX_ITEMS = 5000;
export const MAX_NUMBER = 1_000_000_000; // for weights and values
export const MAX_CAPACITY = MAX_ITEMS * MAX_NUMBER;

/** Random items like in the example, of which about 20 in 100 can be packed. */
export function randomInstance(size, random = Math.random) {
  const numbers = (max) =>
    Array.from({ length: size }, () => 1 + Math.floor(random() * max));
  return { weights: numbers(1000), values: numbers(100), capacity: 20 * size };
}

export function isValid({ weights, values, capacity }) {
  const allowed = (n) => Number.isInteger(n) && n >= 0 && n <= MAX_NUMBER;
  return (
    weights.length === values.length &&
    weights.length >= 1 &&
    weights.length <= MAX_ITEMS &&
    [...weights, ...values].every(allowed) &&
    capacity <= MAX_CAPACITY
  );
}

export function totals({ weights, values }, packing) {
  let weight = 0;
  let value = 0;
  for (const i of packing) {
    weight += weights[i];
    value += values[i];
  }
  return { weight, value };
}
