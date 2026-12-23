// Tests of the domains without a solver, created in December 2026.
import assert from "node:assert/strict";
import { test } from "node:test";
import { Domain } from "./domain.js";

test("intervals are sorted and merged", () => {
  // 1 to 4 and 5 to 6 have no gap, so they are one interval.
  const domain = Domain.fromIntervals([[9], [5, 6], [1, 4], [7, 3]]);
  assert.equal(`${domain}`, "[1, 6][9]");
  assert.equal(domain.size(), 7);
  assert.deepEqual([domain.min(), domain.max()], [1, 9]);
  assert.ok(domain.contains(9) && !domain.contains(8));
});

test("set operations", () => {
  const domain = new Domain([1, 6, 9, 9]);
  const inside = domain.complement().intersectionWith(new Domain(0, 20));
  assert.equal(`${inside}`, "[0][7, 8][10, 20]");
  assert.equal(`${domain.unionWith(inside)}`, "[0, 20]");
  assert.equal(`${domain.negation()}`, "[-9][-6, -1]");
  assert.ok(Domain.allValues().complement().isEmpty());
  assert.ok(domain.intersectionWith(new Domain(7, 8)).isEmpty());
});

test("mistakes are explained", () => {
  assert.throws(() => new Domain([1, 2, 3]), /lower and an upper/);
  assert.throws(() => new Domain(0.5, 2));
});
