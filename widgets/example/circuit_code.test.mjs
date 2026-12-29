// Created in December 2026: costs are found in the code and changed there.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { readCosts, writeCost } from "./circuit_code.js";

const code = readFileSync(new URL("code/circuit.js", import.meta.url), "utf8");
const chart = readFileSync(
  new URL("code/circuit.json", import.meta.url),
  "utf8",
);

test("every edge of the original chart can be changed", () => {
  const costs = readCosts(code);
  for (const { from, to, cost } of JSON.parse(chart).circuits[0])
    assert.equal(costs.get(`${from},${to}`), cost);
});

test("a change only concerns one edge", () => {
  const changed = writeCost(code, "1,3", -5);
  assert.match(changed, /{ from: 1, to: 3, cost: -5 }/);
  assert.equal(readCosts(changed).get("1,3"), -5);
  assert.equal(writeCost(changed, "1,3", 11), code);
});

test("repeated edges and other ways to write them are left alone", () => {
  const twice = `[{ from: 0, to: 1, cost: 1 }, { from: 0, to: 1, cost: 2 }]`;
  assert.equal(readCosts(twice).size, 0);
  assert.equal(readCosts("{ from: 0, to: 1, cost: a + 1 }").size, 0);
  assert.deepEqual([...readCosts("{from:0,to:1,\n  cost:7,}")], [["0,1", 7]]);
});
