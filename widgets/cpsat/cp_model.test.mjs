// Tests of the modelling interface with the real solver, created in December
// 2026. They need `wasm/prebuilt/`, see `testing.mjs`.
import assert from "node:assert/strict";
import { test } from "node:test";
import { library, skip } from "./testing.mjs";

test("expressions, all comparisons, and constants", { skip }, async () => {
  // 2x + 3 <= 12, x >= y + 1, y == 2 leaves 3 <= x <= 4; the objective has an
  // offset, and x appears in it twice.
  const { CpModel, CpSolver, sum } = library;
  const model = new CpModel();
  const [x, y] = [model.newIntVar(0, 10, "x"), model.newIntVar(0, 10, "y")];
  model.add(x.times(2).plus(3).le(12));
  model.add(x.ge(y.plus(1)));
  model.add(y.eq(2));
  const solver = new CpSolver();
  model.maximize(sum([x, x, y], 5));
  assert.equal(await solver.solve(model), "OPTIMAL");
  assert.equal(solver.objectiveValue, 15);
  model.minimize(x.minus(y));
  await solver.solve(model);
  assert.equal(solver.value(x), 3);
  assert.equal(solver.value(x.minus(y).times(10)), 10);
  assert.equal(solver.objectiveValue, 1);
});

test("mistakes are explained", { skip }, async () => {
  const { CpModel, CpSolver, weightedSum } = library;
  const model = new CpModel();
  const x = model.newBoolVar("x");
  assert.throws(() => model.add(x), /comparison/);
  assert.throws(() => model.add(x.times(0.5).le(1)), /whole numbers/);
  assert.throws(() => weightedSum([x], [1, 2]), /one coefficient/);
  model.add(x.ge(2));
  const solver = new CpSolver();
  assert.equal(await solver.solve(model), "INFEASIBLE");
  assert.throws(() => solver.value(x), /no solution.*INFEASIBLE/);
});

test("parameters and the log reach the solver", { skip }, async () => {
  const { CpModel, CpSolver } = library;
  const solver = new CpSolver();
  const lines = [];
  solver.logCallback = (line) => lines.push(line);
  solver.parameters.maxTimeInSeconds = 7;
  await solver.solve(new CpModel());
  assert.equal(lines.length, 0);
  solver.parameters.logSearchProgress = true;
  await solver.solve(new CpModel());
  assert.match(lines.join("\n"), /max_time_in_seconds: 7/);
  solver.parameters.noSuchParameter = 1;
  await assert.rejects(solver.solve(new CpModel()));
});

test("a solve without any answer has a status as well", { skip }, async () => {
  // The solver leaves out fields with default values, and UNKNOWN is one.
  const { CpModel, CpSolver, hooks } = library;
  const solver = new CpSolver();
  solver.parameters.maxTimeInSeconds = 0;
  const model = new CpModel();
  model.newBoolVar("x");
  let solved;
  hooks.onSolved = (response) => (solved = response);
  assert.equal(await solver.solve(model), "UNKNOWN");
  hooks.onSolved = undefined;
  assert.equal(solved.status, "UNKNOWN");
});
