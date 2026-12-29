// Created in December 2026: every problem and its CP-SAT code without a page.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runCode, skip } from "../cpsat/testing.mjs";
import { randomNumbers, towards } from "./geometry.js";
import budget from "./problems/budget.js";
import districts from "./problems/districts.js";
import knapsack from "./problems/knapsack.js";
import roster from "./problems/roster.js";
import triangles from "./problems/triangles.js";
import vehicles from "./problems/vehicles.js";
import { Search } from "./search.js";
import { describe } from "./view.js";

const PROBLEMS = { roster, districts, vehicles, budget, triangles, knapsack };
// What the code prints for the solution as it is.
const ANSWERS = {
  roster: (state) => state.plan,
  districts: (state) => state.district,
  vehicles: (state) => state.tours.map(({ tour }) => tour),
  budget: (state) => state.tour,
  triangles: () => [], // nothing is free
  knapsack: (state) => state.isIn,
};
const create = (name, seed = 5) =>
  new Search(
    PROBLEMS[name],
    PROBLEMS[name].create(randomNumbers(seed)),
    PROBLEMS[name].size.value,
  );
/** A `CodeRunner` that needs no web worker. */
const runner = {
  async run(code, onLine) {
    const print = console.log;
    console.log = (value) => onLine(JSON.stringify(value));
    await runCode(code).finally(() => (console.log = print));
    return { status: "OPTIMAL", wallTime: 0.1 };
  },
};
/** A runner whose code prints this, whatever it is. */
const prints = (line) => ({
  run: async (_, onLine) => onLine(line),
});

for (const [name, problem] of Object.entries(PROBLEMS)) {
  test(`${name}: the start is valid and the same for everybody`, () => {
    for (const seed of [5, 6, 7]) {
      const { state } = create(name, seed);
      assert.ok(problem.isValid(state, ANSWERS[name](state), []));
      assert.deepEqual(state, create(name, seed).state);
    }
  });

  test(`${name}: every piece is drawn once`, () => {
    const keys = problem.pieces(create(name).state).map(({ key }) => key);
    assert.equal(new Set(keys).size, keys.length);
  });

  test(`${name}: moves make it better and never worse`, { skip }, async () => {
    const file = new URL(`code/${name}.js`, import.meta.url);
    const code = readFileSync(file, "utf8");
    const search = create(name);
    const random = randomNumbers(1);
    for (let i = 0; i < 6; i++) {
      const place = search.suggest(random);
      const free = search.pick(place);
      const { saved } = await search.improve(runner, free, place, code);
      assert.ok(saved >= 0, `move ${i} costs ${-saved}`);
    }
    assert.equal(search.moves, 6);
    assert.ok(search.cost < search.start);
  });

  test(`${name}: keeps the solution without a new one`, { skip }, async () => {
    // On a slow phone, CP-SAT may find nothing in time.
    const file = new URL(`code/${name}.js`, import.meta.url);
    const code = readFileSync(file, "utf8").replace(
      "maxTimeInSeconds = 2",
      "maxTimeInSeconds = 0",
    );
    const search = create(name);
    const place = search.centers[0];
    const free = search.pick(place);
    const { saved, printed } = await search.improve(
      runner,
      free,
      place,
      `${code}\nif (solver.hasSolution()) throw new Error("there is one");`,
    );
    assert.deepEqual([saved, printed], [0, []]);
  });

  test(`${name}: nonsense from changed code changes nothing`, async () => {
    const search = create(name);
    const { state } = search;
    const place = search.centers[0];
    const free = search.pick(place);
    for (const line of [undefined, "no JSON", "7", "null", "[[99, -1]]", "{}"])
      await assert.rejects(
        search.improve(prints(line), free, place, ""),
        /The last line that the code prints has to be/,
      );
    assert.equal(search.state, state);
    assert.equal(search.moves, 0);
  });
}

test("answers that break a rule are refused", () => {
  const refuses = (name, change) => {
    const { state } = create(name);
    const answer = structuredClone(ANSWERS[name](state));
    assert.ok(!PROBLEMS[name].isValid(state, change(answer, state), []), name);
  };
  refuses("roster", ([row, ...rest]) => [row.map(() => 1), ...rest]); // no rest
  refuses("districts", (all) => all.map((d, c) => (c % 2 ? d : 0))); // scattered
  refuses("vehicles", (tours) => [tours.flatMap((t, i) => t.slice(i && 1))]);
  refuses("vehicles", ([, ...tours]) => tours); // customers are missing
  refuses("budget", (_, { places }) => [...places.keys()]); // too long
  refuses("knapsack", (isIn) => isIn.map(() => true)); // too heavy
  const { state } = create("triangles");
  const free = triangles.items(state).slice(0, 4);
  const ids = free.map(({ id }) => id);
  assert.ok(!triangles.isValid(state, [], ids)); // leaves a hole
});

for (const name of ["knapsack", "districts"])
  test(`${name}: bars shrink with what is destroyed`, () => {
    // They are the same pieces, so that the picture can change them.
    const search = create(name);
    const { problem, state } = search;
    const all = new Map(problem.pieces(state).map((p) => [p.key, p]));
    const width = (pieces) =>
      pieces.reduce((sum, { attrs }) => sum + attrs.width, 0);
    const free = problem.items(state).slice(0, 40);
    const rest = problem.remains(
      state,
      free.map(({ id }) => id),
    );
    const before = rest.map(({ key }) => all.get(key));
    assert.ok(width(rest) > 0 && width(rest) < width(before));
    assert.deepEqual(problem.remains(state, []), before);
  });

test("a box frees what is in it, up to a limit", () => {
  const search = create("knapsack");
  assert.equal(search.pickBox([0, 0, 1000, 600]).length, 80);
  assert.equal(search.pickBox([0, 0, 1, 1]).length, 0);
  const routes = create("vehicles");
  assert.equal(routes.pickBox([0, 0, 1000, 600]).length, vehicles.size.max);
});

test("a district always keeps an area", () => {
  const search = create("districts");
  const { district } = search.state;
  const free = new Set(districts.allow(search.state, [...district.keys()]));
  const kept = district.filter((_, c) => !free.has(c));
  assert.equal(new Set(kept).size, 6);
});

test("a search is stuck when nothing helps anywhere, until moves grow", async () => {
  const search = create("knapsack");
  const same = prints(JSON.stringify(search.state.isIn));
  while (!search.isStuck) {
    const place = search.suggest();
    await search.improve(same, search.pick(place), place, "");
  }
  assert.equal(search.moves, 80);
  search.resize(20);
  assert.ok(!search.isStuck);
});

/** A runner whose code changes nothing and ends with this status. */
const keeps = (search, status, meanwhile = () => {}) => ({
  async run(_, onLine) {
    meanwhile();
    onLine(JSON.stringify(search.state.isIn));
    return { status };
  },
});
const isOpen = (search, place) =>
  search.suggest(() => 0).toString() === place.toString();

test("changed code gets a chance where the old one failed", async () => {
  const search = create("knapsack");
  const place = search.suggest(() => 0);
  await search.improve(keeps(search, "OPTIMAL"), [], place, "");
  assert.ok(!isOpen(search, place));
  search.retry();
  assert.ok(isOpen(search, place));
});

test("a move of the old size says nothing about the new one", async () => {
  // The reader uses the slider while CP-SAT is solving.
  const search = create("knapsack");
  const place = search.suggest(() => 0);
  const runner = keeps(search, "OPTIMAL", () => search.resize(20));
  await search.improve(runner, [], place, "");
  assert.ok(isOpen(search, place));
});

test("only finished moves prove a local optimum", async () => {
  const search = create("knapsack");
  while (!search.isStuck) {
    const status = search.moves ? "OPTIMAL" : "FEASIBLE"; // one ran out of time
    await search.improve(keeps(search, status), [], search.suggest(), "");
  }
  assert.ok(!search.isProven);
  assert.match(describe({ saved: 0 }, "", search), /did not always finish/);
  search.retry();
  while (!search.isStuck)
    await search.improve(keeps(search, "OPTIMAL"), [], search.suggest(), "");
  assert.match(describe({ saved: 0 }, "", search), /a local optimum/);
});

test("arrow keys go to the next place in their direction", () => {
  const points = [
    [0, 0],
    [10, 1],
    [30, 0],
    [5, 40],
  ];
  assert.deepEqual(towards(points, [0, 0], "ArrowRight"), [10, 1]);
  assert.deepEqual(towards(points, [0, 0], "ArrowDown"), [5, 40]);
  assert.deepEqual(towards(points, [0, 0], "ArrowLeft"), [0, 0]);
});
