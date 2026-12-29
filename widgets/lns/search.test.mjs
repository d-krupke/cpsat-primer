// Tests which moves the tour's search tries again, created in December 2026.
import assert from "node:assert/strict";
import { test } from "node:test";
import { Search } from "./search.js";

const CITIES = [
  [0, 0],
  [10, 0],
  [10, 10],
  [0, 10],
];
/** A search whose moves change nothing and end with this status. */
function create(status = "OPTIMAL", meanwhile = () => {}) {
  const run = async (_, onLine) => {
    meanwhile(search);
    onLine("[0, 1, 2, 3]");
    return { status };
  };
  const search = new Search({ run }, CITIES, [0, 1, 2, 3], 3);
  return search;
}
async function tryAll(search) {
  while (!search.isStuck) await search.improve(search.suggest(), "");
}

test("changed code gets a chance where the old one failed", async () => {
  const search = create();
  await tryAll(search);
  assert.ok(search.isStuck && search.isProven);
  search.retry();
  assert.ok(!search.isStuck);
});

test("a move of the old size says nothing about the new one", async () => {
  // The reader uses the slider while CP-SAT is solving.
  const search = create("OPTIMAL", (search) => search.resize(4));
  await search.improve(0, "");
  assert.equal(
    search.suggest(() => 0),
    0,
  );
});

test("moves that ran out of time prove nothing", async () => {
  const search = create("FEASIBLE");
  await tryAll(search);
  assert.ok(!search.isProven);
});
