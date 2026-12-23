// Checks the finished module in Node: `node test.mjs <folder with cpsat.mjs>`.
// Created in December 2026; the Dockerfile runs it before it hands out a build.
import assert from "node:assert/strict";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const file = resolve(process.argv[2] ?? ".", "cpsat.mjs");
const { solve } = await import(pathToFileURL(file));

const boolean = { domain: [0, 1] };
const range = (n) => [...Array(n).keys()];

// A small knapsack with a known optimum: 4 + 5 of weight, 5 + 6 of value.
const weights = [4, 5, 6, 3];
const values = [5, 6, 6, 2];
const knapsack = {
  variables: weights.map(() => boolean),
  constraints: [
    { linear: { vars: range(4), coeffs: weights, domain: [0, 9] } },
  ],
  objective: {
    vars: range(4),
    coeffs: values.map((v) => -v),
    scaling_factor: -1,
  },
};
const log = [];
const response = await solve(knapsack, {}, (line) => log.push(line));
assert.equal(response.status, "OPTIMAL");
assert.equal(response.objective_value, 11);
assert.deepEqual(response.solution, ["1", "1", "0", "0"]);
assert.match(log.join("\n"), /Starting CP-SAT solver/);

// Infeasible: three pigeons in two holes.
const pigeons = {
  variables: range(3).map(() => ({ domain: [0, 1] })),
  constraints: [
    { all_diff: { exprs: range(3).map((v) => ({ vars: [v], coeffs: [1] })) } },
  ],
};
assert.equal((await solve(pigeons)).status, "INFEASIBLE");

// Scheduling: search and propagation beyond linear constraints. The jobs need
// 2 + 3 + 4 time units on one machine, so the last one ends at 9.
const durations = [2, 3, 4];
const jobs = {
  variables: range(4).map(() => ({ domain: [0, 20] })),
  constraints: [
    ...durations.map((size, i) => ({
      interval: {
        start: { vars: [i], coeffs: [1] },
        size: { offset: size },
        end: { vars: [i], coeffs: [1], offset: size },
      },
    })),
    { no_overlap: { intervals: range(3) } },
    ...durations.map((size, i) => ({
      linear: { vars: [3, i], coeffs: [1, -1], domain: [size, 100] },
    })),
  ],
  objective: { vars: [3], coeffs: [1] },
};
assert.equal((await solve(jobs)).objective_value, 9);

// A knapsack with ten capacities is too hard for two seconds, so this run has to
// stop at the time limit with a solution instead of blocking.
let seed = 1;
const random = (n) => {
  seed = (seed * 48271) % 2147483647;
  return 1 + (seed % n);
};
const items = range(150);
const hard = {
  variables: items.map(() => boolean),
  constraints: range(10).map(() => {
    const coeffs = items.map(() => random(1000));
    const capacity = Math.floor(coeffs.reduce((a, b) => a + b) / 2);
    return { linear: { vars: items, coeffs, domain: [0, capacity] } };
  }),
  objective: { vars: items, coeffs: items.map(() => -400 - random(200)) },
};
const start = performance.now();
const limited = await solve(hard, { max_time_in_seconds: 2 });
const seconds = (performance.now() - start) / 1000;
assert.equal(limited.status, "FEASIBLE");
assert.ok(seconds > 1.5 && seconds < 5, `stopped after ${seconds} s`);

// Mistakes are reported, and the module still works afterwards.
await assert.rejects(solve({ variables: [{ domain: [3] }] }), /Model:/);
await assert.rejects(solve(knapsack, { typo: 1 }), /Parameters:.*typo/s);
assert.equal((await solve(knapsack)).objective_value, 11);
console.log(
  `module works; stopped after ${seconds.toFixed(1)} s at the limit of 2 s`,
);
