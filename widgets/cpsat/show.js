// How `console.log` of the reader's code shows a value, created in December 2026.
// It must not fail, whatever that is: printing is no reason to end a run.

/** JSON has no BigInt, but the response of the solver does. */
const plain = (_, value) => {
  if (typeof value !== "bigint") return value;
  const number = Number(value);
  return Number.isSafeInteger(number) ? number : String(value);
};

export function show(value) {
  if (Array.isArray(value)) return `[${value.map(show).join(", ")}]`;
  if (value === null || typeof value !== "object") return String(value);
  if (value instanceof Error) return String(value);
  try {
    return JSON.stringify(value, plain);
  } catch {
    return String(value); // it contains itself
  }
}
