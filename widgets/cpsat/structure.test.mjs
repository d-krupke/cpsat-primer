// Created in December 2026: what charts read from models.
import assert from "node:assert/strict";
import { test } from "node:test";
import { findStructure, shortNames } from "./structure.js";
import { library, skip } from "./testing.mjs";

async function solve(build) {
  const model = new library.CpModel();
  build(model);
  const solver = new library.CpSolver();
  await solver.solve(model);
  return findStructure(model.modelProto, solver.responseProto.solution);
}

test("a circuit has the costs of the objective", { skip }, async () => {
  const { circuits } = await solve((model) => {
    const [a, b, loop] = ["a", "b", "loop"].map((n) => model.newBoolVar(n));
    model.addCircuit([[0, 1, a], [1, 0, b], [2, 2, loop]]); // prettier-ignore
    model.add(a.eq(1));
    model.maximize(a.times(3).plus(loop)); // stored with the opposite sign
  });
  assert.deepEqual(circuits, [
    [
      { from: 0, to: 1, cost: 3, isUsed: true },
      { from: 1, to: 0, cost: null, isUsed: true },
      { from: 2, to: 2, cost: 1, isUsed: true },
    ],
  ]);
});

test("a schedule knows machines, tasks, and starts", { skip }, async () => {
  const { schedules } = await solve((model) => {
    const { Domain } = library;
    const domain = Domain.fromIntervals([[2, 2], [7, 9]]); // prettier-ignore
    const start = model.newIntVarFromDomain(domain, "start_a");
    model.add(start.le(5));
    for (const [room, isUsed] of [
      ["red", 1],
      ["blue", 0],
    ]) {
      const name = `a_in_${room}`;
      const intervals = [
        model.newOptionalFixedSizeIntervalVar(start, 4, isUsed, name),
        model.newFixedSizeIntervalVar(20, 3, `b_in_${room}`),
      ];
      model.addNoOverlap(intervals);
    }
  });
  assert.deepEqual(
    schedules.map(({ name }) => name),
    ["red", "blue"],
  );
  const [bar, constant] = schedules[0].bars;
  const starts = [[2, 2], [7, 9]]; // prettier-ignore
  const task = "start_a";
  assert.deepEqual(bar, { start: 2, size: 4, isPresent: true, task, starts });
  assert.equal(schedules[1].bars[0].isPresent, false);
  assert.equal(constant.start, 20); // without a variable
  assert.equal(constant.task, "b_in_red");
});

test("a packing includes the room that is left", { skip }, async () => {
  const { packings } = await solve((model) => {
    const x = model.newIntVar(1, 6, "x");
    model.minimize(x);
    model.addNoOverlap2D(
      [model.newFixedSizeIntervalVar(x, 4, "")],
      [model.newFixedSizeIntervalVar(0, 5, "")],
    );
  });
  const box = { x: 1, y: 0, width: 4, height: 5, isPacked: true };
  assert.deepEqual(packings, [{ width: 10, height: 5, boxes: [box] }]);
});

test("without a solution or with a huge model, there is nothing", () => {
  const nothing = { circuits: [], schedules: [], packings: [] };
  assert.deepEqual(findStructure({}, undefined), nothing);
  const many = Array(5000).fill(0);
  const circuit = { tails: many, heads: many, literals: many };
  const proto = { variables: [{ domain: [0, 1] }], constraints: [{ circuit }] };
  assert.deepEqual(findStructure(proto, [1n]), nothing);
});

test("names lose what they have in common", () => {
  assert.deepEqual(shortNames(["start_a_1", "start_a_2"]), ["1", "2"]);
  assert.deepEqual(shortNames(["start_meeting_a"]), ["start_meeting_a"]);
  assert.deepEqual(shortNames(["ab", "ac"]), ["ab", "ac"]);
});
