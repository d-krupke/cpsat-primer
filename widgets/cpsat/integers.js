// Exact 64-bit integers for the modelling interface, created in December 2026.
//
// CP-SAT works with 64 bit, JavaScript's numbers are exact only up to 2^53. So
// an integer is a number where that is exact and a BigInt beyond; `add` and
// `multiply` switch between the two on their own. Fractions, which only
// objectives may have, stay ordinary numbers.
export const LOWEST = -(2n ** 63n);
export const HIGHEST = 2n ** 63n - 1n;

/** Whether this is an integer that has not lost any digits. */
export const isInteger = (value) =>
  typeof value === "bigint" || Number.isSafeInteger(value);

const simplify = (value) => {
  const number = Number(value);
  return Number.isSafeInteger(number) ? number : value;
};

/** The integer in its usual form; anything else is an error. */
export function integer(value) {
  if (!isInteger(value))
    throw new TypeError(
      `Expected a whole number, got ${value}. Beyond 2^53, write it like 123n.`,
    );
  return typeof value === "bigint" ? simplify(value) : value + 0; // no -0
}

function combine(a, b, onNumbers, onBigInts) {
  if (typeof a === "number" && typeof b === "number") {
    const result = onNumbers(a, b) + 0;
    if (Number.isSafeInteger(result) || !(isInteger(a) && isInteger(b)))
      return result;
  } else if (!isInteger(a) || !isInteger(b))
    return onNumbers(Number(a), Number(b));
  return simplify(onBigInts(BigInt(a), BigInt(b)));
}

export const add = (a, b) =>
  combine(
    a,
    b,
    (x, y) => x + y,
    (x, y) => x + y,
  );
export const multiply = (a, b) =>
  combine(
    a,
    b,
    (x, y) => x * y,
    (x, y) => x * y,
  );

/** For the model: JSON has no 64-bit integers, so protobuf also takes text. */
export function toJson(value) {
  const exact = integer(value);
  if (exact < LOWEST || exact > HIGHEST)
    throw new RangeError(`${exact} does not fit into 64 bit.`);
  return typeof exact === "bigint" ? String(exact) : exact;
}
export const fromJson = (value) =>
  typeof value === "string" ? simplify(BigInt(value)) : value;
