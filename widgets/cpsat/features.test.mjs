// Tests of what only shows when solving, created in December 2026: callbacks,
// exact integers, and reading solutions. They also show whether an update of
// or-tools-wasm keeps what the examples need. That all constraints are translated
// correctly is checked by `tests/test_cpsat_javascript.py`.
import assert from "node:assert/strict";
import { test } from "node:test";
import { library, skip } from "./testing.mjs";

/** Maximize x + y with x + 2y <= 14 and more; the best objective is 11. */
function smallModel() {
  const model = new library.CpModel();
  const [x, y] = [model.newIntVar(0, 10, "x"), model.newIntVar(0, 10, "y")];
  model.add(x.plus(y.times(2)).le(14));
  model.addMultiplicationEquality(model.newIntVar(0, 20, "xy"), x, y);
  model.maximize(x.plus(y));
  return { model, x, y };
}

test("callbacks get every solution and all bounds", { skip }, async () => {
  const { CpSolver, CpSolverSolutionCallback } = library;
  const { model, x, y } = smallModel();
  const solver = new CpSolver();
  const [found, bounds] = [[], []];
  solver.bestBoundCallback = (bound) => bounds.push(bound);
  class Recorder extends CpSolverSolutionCallback {
    onSolutionCallback() {
      assert.equal(this.value(x.plus(y)), this.objectiveValue);
      found.push(this.objectiveValue);
    }
  }
  const solutionCallback = new Recorder();
  assert.equal(await solver.solve(model, { solutionCallback }), "OPTIMAL");
  assert.equal(found.at(-1), solver.objectiveValue);
  assert.equal(bounds.at(-1), solver.objectiveValue);
  assert.deepEqual(
    found,
    [...new Set(found)].sort((a, b) => a - b),
  );
});

test("a maximum of zero is no negative zero", { skip }, async () => {
  const { CpModel, CpSolver } = library;
  const model = new CpModel();
  model.maximize(model.newIntVar(-5, 0, "x"));
  const solver = new CpSolver();
  assert.equal(await solver.solve(model), "OPTIMAL");
  assert.ok(Object.is(solver.objectiveValue, 0));
  assert.ok(Object.is(solver.bestObjectiveBound, 0));
});

test("all solutions can be enumerated or stopped", { skip }, async () => {
  // Two different numbers out of 0 to 3 have 4 * 3 = 12 solutions.
  const { CpModel, CpSolver, CpSolverSolutionCallback } = library;
  const model = new CpModel();
  const [x, y] = [model.newIntVar(0, 3, "x"), model.newIntVar(0, 3, "y")];
  model.addAllDifferent(x, y);
  const enumerate = async (limit) => {
    const solver = new CpSolver();
    solver.parameters.enumerateAllSolutions = true;
    const callback = new CpSolverSolutionCallback();
    const seen = new Set();
    callback.onSolutionCallback = () => {
      seen.add(`${callback.value(x)} ${callback.value(y)}`);
      if (seen.size === limit) callback.stopSearch();
    };
    const status = await solver.solve(model, { solutionCallback: callback });
    return [status, seen.size];
  };
  assert.deepEqual(await enumerate(), ["OPTIMAL", 12]);
  assert.deepEqual(await enumerate(5), ["FEASIBLE", 5]);
});

test(
  "the log can stop the search, and errors are passed on",
  { skip },
  async () => {
    const { CpSolver } = library;
    const { model } = smallModel();
    const solver = new CpSolver();
    solver.parameters.logSearchProgress = true;
    solver.logCallback = () => {
      throw new Error("from the callback");
    };
    await assert.rejects(solver.solve(model), /from the callback/);
    solver.logCallback = () => solver.stopSearch();
    assert.notEqual(await solver.solve(model), "OPTIMAL");
    solver.logCallback = () => {};
    assert.equal(await solver.solve(model), "OPTIMAL"); // still usable
  },
);

test("integers beyond 2^53 stay exact", { skip }, async () => {
  const { CpModel, CpSolver } = library;
  const model = new CpModel();
  const x = model.newIntVar(0, 2n ** 60n, "x");
  model.add(x.times(2).eq(2n ** 55n + 2n));
  const solver = new CpSolver();
  await solver.solve(model);
  assert.equal(solver.value(x), 2n ** 54n + 1n);
  assert.equal(solver.value(x.minus(2n ** 54n)), 1); // a number if it fits
  assert.throws(() => model.newIntVar(0, 2n ** 70n), RangeError);
});

test("fractions in the objective", { skip }, async () => {
  const { CpModel, CpSolver } = library;
  const model = new CpModel();
  const x = model.newIntVar(0, 3, "x");
  model.maximize(x.times(0.5).plus(0.25));
  const solver = new CpSolver();
  await solver.solve(model);
  assert.ok(Math.abs(solver.objectiveValue - 1.75) < 1e-6);
});

test("schedules, also in a copy of the model", { skip }, async () => {
  const { CpModel, CpSolver } = library;
  const model = new CpModel();
  const starts = [3, 2, 4].map((size, i) => {
    const start = model.newIntVar(0, 20, `start${i}`);
    return { start, task: model.newFixedSizeIntervalVar(start, size, `t${i}`) };
  });
  const chosen = model.newBoolVar("chosen");
  const other = model.newOptionalFixedSizeIntervalVar(0, 9, chosen.not(), "o");
  model.add(chosen.eq(1));
  const tasks = starts.map(({ task }) => task);
  model.addNoOverlap([...tasks, other]);
  const end = model.newIntVar(0, 20, "end");
  const ends = tasks.map((task) => task.endExpr());
  model.addMaxEquality(end, ends);
  model.minimize(end);
  const solver = new CpSolver();
  await solver.solve(model);
  assert.equal(solver.value(end), 9);
  assert.ok(ends.some((e) => solver.value(e) === 9));
  assert.equal(other.presenceLiterals()[0].index, chosen.not().index);

  const copy = model.clone();
  assert.ok(copy instanceof CpModel);
  copy.add(copy.getIntervalVarFromProtoIndex(0).startExpr().ge(8));
  await solver.solve(copy);
  assert.equal(solver.value(copy.getIntVarFromProtoIndex(end.index)), 11);
  await solver.solve(model); // the original is unchanged
  assert.equal(solver.value(end), 9);
});

test("assumptions explain what cannot be true", { skip }, async () => {
  const { CpModel, CpSolver } = library;
  const model = new CpModel();
  const [a, b, c] = ["a", "b", "c"].map((name) => model.newBoolVar(name));
  model.addAtMostOne(a, b);
  model.addAssumptions([a, b, c]);
  const solver = new CpSolver();
  assert.equal(await solver.solve(model), "INFEASIBLE");
  const conflict = solver.sufficientAssumptionsForInfeasibility();
  assert.ok(conflict.includes(a.index) && conflict.includes(b.index));
});

test("wrong models are refused", { skip }, async () => {
  const { CpModel, CpSolver } = library;
  const { model, x, y } = smallModel();
  assert.throws(() => new CpModel().add(x.le(1)), /different CpModel/);
  assert.throws(() => x.not());
  assert.throws(() => model.addBoolOr(x), /Boolean/);
  assert.throws(() => model.newIntervalVar(x.plus(y), 1, 2), /start/);
  assert.throws(() => model.addNoOverlap([x]), /interval/);
  assert.equal(await model.validate(), "");
  assert.match(await model.modelStats(), /#Variables: 3/);
  model.newIntVar(5, 2, "impossible");
  assert.notEqual(await model.validate(), "");
  await assert.rejects(new CpSolver().solve(model), /impossible/);
});

test("the summary and an empty model", { skip }, async () => {
  const { CpModel, CpSolver } = library;
  const solver = new CpSolver();
  await solver.solve(new CpModel());
  assert.ok(solver.hasSolution());
  assert.equal(solver.objectiveValue, 0);
  assert.match(solver.responseStats(), /status: OPTIMAL/);
});

test("parameters may have their names from Python", { skip }, async () => {
  const { CpSolver } = library;
  const { model } = smallModel();
  const solver = new CpSolver();
  const lines = [];
  solver.logCallback = (line) => lines.push(line);
  solver.parameters.log_search_progress = true;
  solver.parameters.max_time_in_seconds = 5;
  assert.equal(await solver.solve(model), "OPTIMAL");
  assert.match(lines.join("\n"), /max_time_in_seconds: 5/);
});

test("a forgotten await is explained", { skip }, async () => {
  const { CpSolver } = library;
  const { model, x } = smallModel();
  const solver = new CpSolver();
  const status = solver.solve(model);
  assert.throws(() => solver.value(x), /Write `await`/);
  assert.equal(await status, "OPTIMAL");
  assert.ok(solver.value(x) >= 0);
});

test(
  "models may be larger than the solver's stack of 8 MB",
  { skip },
  async () => {
    const { CpModel, CpSolver } = library;
    const model = new CpModel();
    const name = "a long name ".repeat(20);
    for (let i = 0; i < 50_000; i++) model.newBoolVar(name);
    assert.equal(await new CpSolver().solve(model), "OPTIMAL");
  },
);
