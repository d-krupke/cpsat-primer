// The costs of edges in the code of the round trip, created in December 2026.
// The code is the only place where they are stored: `circuit_chart.js` shows those
// that can be found there as fields, and `edit_costs.js` writes changes back.
const EDGE =
  /(\{\s*from:\s*(\d+),\s*to:\s*(\d+),\s*cost:\s*)(-?\d+)(?=\s*,?\s*\})/g;
export const LARGEST = 1_000_000;

export const keyOf = ({ from, to }) => `${from},${to}`;

/** From `keyOf` to the cost, without edges that are there several times. */
export function readCosts(code) {
  const costs = new Map();
  const repeated = new Set();
  for (const [, , from, to, cost] of code.matchAll(EDGE)) {
    const key = keyOf({ from, to });
    if (costs.has(key)) repeated.add(key);
    costs.set(key, Number(cost));
  }
  for (const key of repeated) costs.delete(key);
  return costs;
}

export const writeCost = (code, key, cost) =>
  code.replace(EDGE, (all, start, from, to) =>
    keyOf({ from, to }) === key ? start + cost : all,
  );
