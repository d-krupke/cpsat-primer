// Tests of the knapsack example without a browser, created in December 2026.
// `tests/test_widgets.py` runs them; alone: `node --test widgets/*/*.test.mjs`.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import {
  codeFor,
  hasOriginalModel,
  readInputs,
  readPython,
  writeInputs,
} from "./code.js";
import { randomInstance, totals } from "./instance.js";
import { ticks } from "./plot.js";

const root = new URL("../../", import.meta.url);
const chapter = readFileSync(new URL("chapters/intro.md", root), "utf8");
const small = { weights: [1, 2], values: [3, 4], capacity: 5 };

test("the chapter's example is readable", () => {
  // The widget takes its items from the page, so editing the chapter counts.
  const instance = readPython(chapter);
  assert.equal(instance.weights.length, 100);
  assert.equal(instance.capacity, 2000);
  // Its printed selection has to be what the chart will show.
  const printed = JSON.parse(chapter.match(/^Optimal selection: (.*)$/m)[1]);
  const { weight, value } = totals(instance, printed);
  assert.equal(value, 1161);
  assert.ok(weight <= instance.capacity);
});

test("a missing list is an error that names it", () => {
  assert.throws(() => readPython("weights = [1]\ncapacity = 1"), /values/);
});

test("items survive the way into the code and back", () => {
  const code = codeFor(small);
  assert.match(code, /^const weights = \[1, 2\];$/m);
  assert.deepEqual(readInputs(code), small);
  const other = { weights: [7], values: [0], capacity: 0 };
  assert.deepEqual(readInputs(writeInputs(code, other)), other);
});

test("rewriting the items keeps the reader's other changes", () => {
  const code = `${codeFor(small)}// mine`;
  assert.match(writeInputs(code, { ...small, capacity: 9 }), /= 9;[^]*mine$/);
});

test("inputs that are not plain valid numbers are not read", () => {
  // Otherwise, the chart would show something else than the code solves.
  const code = codeFor(small);
  const changes = [
    ["[1, 2]", "[1, 2].map((w) => 2 * w)"],
    ["[1, 2]", "[1, 2, 3]"],
    ["[1, 2]", "[1,, 2]"],
    ["[1, 2]", "[1, -2]"],
    ["[1, 2]", "[1, 9999999999]"],
    ["capacity = 5", "capacity = 5 * 2"],
    ["capacity = 5", "capacity = [5]"],
    ["const weights", "const other"],
  ];
  for (const [before, after] of changes)
    assert.equal(readInputs(code.replace(before, after)), undefined, after);
});

test("only changed numbers leave the model the original one", () => {
  // This decides whether the page may claim a proven optimum.
  const code = codeFor(small);
  assert.ok(hasOriginalModel(code));
  assert.ok(!hasOriginalModel(code.replace(".le(capacity)", ".le(3)")));
  assert.ok(!hasOriginalModel(code.replace("maximize", "minimize")));
});

test("random instances have the requested size and positive numbers", () => {
  // The extreme results of Math.random must stay in the range as well.
  for (const random of [() => 0, () => 0.999999]) {
    const { weights, values, capacity } = randomInstance(7, random);
    assert.equal(weights.length, 7);
    assert.ok(weights.every((w) => w >= 1 && w <= 1000));
    assert.ok(values.every((v) => v >= 1 && v <= 100));
    assert.equal(capacity, 140);
  }
});

test("axes start at 0, cover the maximum, and use whole numbers", () => {
  for (const max of [0, 1, 3, 100, 982, 1_000_000, 999_999_999]) {
    const all = ticks(max);
    assert.equal(all[0], 0);
    assert.ok(all.at(-1) >= max && all.length <= 6);
    assert.ok(all.every(Number.isInteger), String(all));
  }
});
