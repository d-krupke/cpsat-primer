// The data of readers in every problem, created in December 2026. What tables and
// files may look like in general is tested in `../instances/`.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runCode, skip } from "../cpsat/testing.mjs";
import { integer, randomNumbers, range } from "./geometry.js";
import budget from "./problems/budget.js";
import districts from "./problems/districts.js";
import knapsack from "./problems/knapsack.js";
import roster from "./problems/roster.js";
import triangles from "./problems/triangles.js";
import vehicles from "./problems/vehicles.js";
import { Search } from "./search.js";

const PROBLEMS = { roster, districts, vehicles, budget, triangles, knapsack };
const runner = {
  async run(code, onLine) {
    const print = console.log;
    console.log = (value) => onLine(JSON.stringify(value));
    await runCode(code).finally(() => (console.log = print));
    return { status: "OPTIMAL", wallTime: 0.1 };
  },
};
const open = (name, text) => {
  const { instance, notes } = PROBLEMS[name].read(text);
  const state = PROBLEMS[name].start(instance, randomNumbers(5));
  return { state, notes, instance };
};

/** Lines with random numbers up to each of `ends`. */
function table(count, ...ends) {
  const random = randomNumbers(3);
  const row = () => ends.map((end) => integer(random, 1, end)).join();
  return range(count).map(row).join("\n");
}
const grid = range(36).map((i) => `${i % 6},${Math.floor(i / 6)}`);
const DAYS = range(28).map((d) => `D${d + 1}`);
const bigRoster = [
  ["name", ...DAYS],
  ...range(30).map((p) => [
    `Person ${p}`,
    ...DAYS.map((_, d) => ((p + d) % 9 ? "" : "x")),
  ]),
  ...["early", "late", "night"].map((s) => [s, ...DAYS.map(() => 6)]),
].join("\n");
const smallRoster = `;Sat;Sun;Mon;Tue;Wed;Thu;Fri
Ada;;x;;;;;
Ben;yes;;-
EARLY;1;1;1;1;1;1;1
late;0;0;0;0;0;0;0
night;0;0;0;0;0;0;0`;

// The largest, the smallest, and strange ones that are allowed
const INSTANCES = {
  roster: { largest: bigRoster, small: smallRoster },
  districts: {
    largest: `districts: 8\n${table(300, 9000, 5000, 100000)}`,
    small: "districts: 2\n0,0\n1,0\n0,1\n1,1",
    grid: grid.join("\n"),
    line: range(20)
      .map((i) => `${i},0,${i}`)
      .join("\n"),
  },
  vehicles: {
    largest: `capacity: 100\n${table(300, 9000, 5000, 20)}`,
    small: "0,0\n5,5",
    "same places": "0,0,0\n5,5,3\n5,5,0\n5,5,4\n0,0,1",
  },
  budget: {
    largest: `length: 30000\n${table(300, 9000, 5000, 50)}`,
    small: "length: 14.2\n0,0\n5,5\n9,9",
    "without prizes": "0,0,0\n5,5,0\n5,6,0\n1,2,0",
  },
  triangles: {
    largest: table(200, 90000, 50000),
    small: "0,0\n1,0\n0,1",
    grid: grid.join("\n"),
  },
  knapsack: {
    largest: `capacity: 100000\n${table(1000, 900, 900)}`,
    small: "3,4",
    "no capacity": "capacity: 0\n3,4\n0,5\n0,0",
  },
};

for (const [name, instances] of Object.entries(INSTANCES)) {
  const problem = PROBLEMS[name];

  test(`${name}: the text of a random problem gives the same picture`, () => {
    const first = problem.create(randomNumbers(5));
    const text = problem.format(first);
    const { state, notes } = open(name, text);
    assert.equal(problem.format(state), text);
    assert.deepEqual(notes, []);
    const places = (s) => problem.items(s).map(({ at }) => at.map(Math.round));
    if (name === "triangles") return; // its items are not in the text
    places(state).forEach((at, i) =>
      at.forEach((v, k) => assert.ok(Math.abs(v - places(first)[i][k]) < 5)),
    );
  });

  for (const [kind, text] of Object.entries(instances))
    test(`${name}: ${kind} is drawn and solved`, { skip }, async () => {
      const { state } = open(name, text);
      const drawn = JSON.stringify(problem.pieces(state));
      assert.ok(!/null|NaN|undefined|Infinity/.test(drawn), "strange numbers");
      const keys = problem.pieces(state).map(({ key }) => key);
      assert.equal(new Set(keys).size, keys.length);

      const url = new URL(`code/${name}.js`, import.meta.url);
      const code = readFileSync(url, "utf8");
      const search = new Search(problem, state, problem.size.value);
      const [width, height] = search.view;
      assert.ok(
        search.centers.every(
          ([x, y]) => x > 0 && y > 0 && x < width && y < height,
        ),
      );
      const random = randomNumbers(1);
      for (let i = 0; i < 3; i++) {
        const place = search.suggest(random);
        if (!place) break;
        const free = search.pick(place);
        if (!free.length) continue;
        problem.remains?.(search.state, free);
        const { saved } = await search.improve(runner, free, place, code);
        assert.ok(saved >= 0, `move ${i} costs ${-saved}`);
      }
      Object.values(search.numbers).forEach((n) => assert.ok(!/NaN/.test(n)));
    });
}

test("what is not in the text is chosen and told", () => {
  const notes = (name, text) => open(name, text).notes.join(" ");
  assert.match(notes("knapsack", "10,2\n20,3"), /40 % of the weight/);
  assert.match(notes("vehicles", "0,0\n300,0\n0,300"), /one unit.* 6 units/);
  assert.match(notes("budget", "0,0\n300,0\n0,300"), /the same.* 720 long/);
  assert.match(notes("districts", grid.join("\n")), /there are 6/);
});

test("a given length is in the unit of the coordinates", () => {
  // These are enlarged, as distances are whole numbers.
  const { instance } = open("budget", "length: 2.5\n0,0\n1,0\n0,1");
  assert.deepEqual([instance.budget, instance.places[1][0]], [250, 100]);
});

test("files of the CVRPLIB have everything", () => {
  const { instance, notes } = open(
    "vehicles",
    `EDGE_WEIGHT_TYPE : EUC_2D\nCAPACITY : 9\nNODE_COORD_SECTION\n1 0 0\n2 90 0
3 0 90\nDEMAND_SECTION\n1 4\n2 0\n3 9\nDEPOT_SECTION\n2\n-1\nEOF`,
  );
  assert.deepEqual(instance.demand, [0, 4, 9]);
  assert.deepEqual([instance.capacity, notes], [9, []]);
});

test("rosters keep names, days, and wishes", () => {
  const { instance } = open("roster", smallRoster);
  assert.deepEqual(instance.names, ["Ada", "Ben"]);
  assert.equal(instance.days[0], "Sat");
  assert.equal(instance.wishes.join(" "), "0,1 1,0");
  assert.deepEqual(instance.demand[6], [0, 1, 0, 0]);
});

test("impossible problems are explained", () => {
  const without = (line) => smallRoster.replace(new RegExp(`\n${line}.*`), "");
  for (const [name, text, message] of [
    ["vehicles", "capacity: 5\n0,0,0\n9,9,6", /needs 6 units, but .* 5/],
    ["budget", "length: 100\n0,0\n0,300", /no place can be reached/],
    ["budget", "length: 9999999\n0,0\n0,300", /too large/],
    ["districts", "districts: 9\n0,0\n0,300", /At least 4 areas/],
    ["districts", `districts: 9\n${grid.join("\n")}`, /2 to 8/],
    ["districts", "districts: 3\n0,0\n0,1\n1,0\n1,1", /at least 6 areas/],
    ["districts", "districts: 2\n0,0\n0,0\n1,0\n1,1", /same place/],
    ["triangles", "0,0\n1,1\n2,2\n5,5", /on one line/],
    ["triangles", "0,0\n1,1\n0,0\n5,3", /1 of the points/],
    ["knapsack", table(1001, 9, 9), /1,001 items, but at most 1,000/],
    ["roster", without("late"), /"late" .* missing/],
    ["roster", without("Ben"), /1 people, but 2 to 30/],
    ["roster", smallRoster.replace("yes", "maybe"), /Line 3: "maybe" for Sat/],
    ["roster", smallRoster.replace("1;1;1", "1;;1"), /Line 4: .* Sun is miss/],
    ["roster", "name,Mon\nAda,x", /found 1 days/],
  ])
    assert.throws(() => PROBLEMS[name].read(text), { message }, text);
});
