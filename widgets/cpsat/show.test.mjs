// Tests what `console.log` shows in the examples, created in December 2026.
import assert from "node:assert/strict";
import { test } from "node:test";
import { show } from "./show.js";
import { library, skip } from "./testing.mjs";

test("values look like in a console", () => {
  assert.equal(show([1, "a", [true, null]]), "[1, a, [true, null]]");
  assert.equal(show({ a: 1 }), '{"a":1}');
  assert.equal(show(new Error("no")), "Error: no");
});

test("integers of 64 bits and circles do not end a run", () => {
  assert.equal(show({ a: 5n, b: [2n ** 60n] }), `{"a":5,"b":["${2n ** 60n}"]}`);
  const circle = {};
  circle.self = circle;
  assert.equal(typeof show(circle), "string");
});

test("the whole response can be printed", { skip }, async () => {
  const { CpModel, CpSolver } = library;
  const model = new CpModel();
  model.maximize(model.newIntVar(0, 7, "x"));
  const solver = new CpSolver();
  await solver.solve(model);
  assert.match(show(solver.responseProto), /"status":"OPTIMAL"/);
});
