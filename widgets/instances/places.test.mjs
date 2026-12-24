// Places from tables and benchmark files, created in December 2026. What tables may
// look like in general is tested in `items.test.mjs`.
import assert from "node:assert/strict";
import { test } from "node:test";
import { fit, formatPlaces, putOnMap, readPlaces, shrink } from "./places.js";
import { integer } from "./table.js";

const read = (text, more) =>
  readPlaces(text, { what: "cities", example: "120,45", most: 5, ...more });
const near = (a, b) => assert.ok(Math.abs(a - b) < 0.02 * b, `${a} not ${b}`);

test("coordinates are found by name or by order", () => {
  const places = [
    [100, 20.5],
    [-300, 7],
  ];
  for (const text of [
    "100,20.5\n-300,7",
    "x;y\n100;20,5\n-300;7", // from a German spreadsheet
    "Y\tname\tX\n20.5\tHome\t100\n7\tWork\t-3e2",
  ])
    assert.deepEqual(read(text).places, places, text);
  const { names } = read("name,x,y\nHome,100,1\nWork,300,2");
  assert.deepEqual(names, ["Home", "Work"]);
});

test("latitude and longitude become kilometers", () => {
  // Berlin and Hamburg are 255 km apart, and Hamburg is in the north west.
  const { places, notes } = read(
    "city,lat,lon\nBerlin,52.52,13.405\nHamburg,53.551,9.994",
  );
  const [[x1, y1], [x2, y2]] = places;
  near(Math.hypot(x1 - x2, y1 - y2), 255);
  assert.ok(x2 < x1 && y2 > y1);
  assert.match(notes.join(), /kilometers/);
});

test("small maps are enlarged, as distances are whole numbers", () => {
  const { places, notes } = read("0.25,0.5\n0.75,0.5");
  assert.equal(String(places), "250,500,750,500");
  assert.match(notes.join(), /multiplied by 1,000/);
  const town = read("lat,lon\n52.52,13.40\n52.53,13.41");
  assert.match(town.notes.join(), /meters/);
  near(town.places[1][1] - town.places[0][1], 1112);
});

test("benchmark files are read with everything in them", () => {
  const text = `NAME : mini
COMMENT : 3 customers
TYPE : CVRP
DIMENSION : 3
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 90
NODE_COORD_SECTION
1 38.0 46
2 5.9e1 46
 3 96 42
DEMAND_SECTION
1 7
2 0
3 16
DEPOT_SECTION
 2
 -1
EOF
`;
  const demand = { a: "a demand", names: ["demand"], read: integer(99) };
  const found = read(text, { columns: { demand } });
  // The depot comes first, as in all examples.
  assert.equal(String(found.places), "59,46,38,46,96,42");
  assert.equal(String(found.values.map((v) => v.demand)), "0,7,16");
  assert.deepEqual(found.settings, { capacity: 90 });
  assert.throws(() => read(text.replace("EUC_2D", "GEO")), /Line 5: .* GEO/);
  assert.throws(() => read(text.replace("5.9e1", "?")), /Line 9: .* not a num/);
});

test("mistakes are explained", () => {
  for (const [text, message, more] of [
    ["", /no cities. Write one per line, like 120,45/],
    ["1,2,3", /expected x and y, but found 3 columns/],
    ["1,2\n3,north", /^Line 2: the y "north" is not a number/],
    ["lat,lon\n95,3", /^Line 2: the latitude 95 is not between/],
    ["1,2\n".repeat(6), /6 cities, but at most 5/],
    ["1,2\n1,3", /At least 3/, { least: 3 }],
    ["1,2\n1,2", /same place/, { least: 2 }],
  ])
    assert.throws(() => read(text, more), { message }, text.slice(0, 30));
});

test("a picture keeps the proportions, and north is up", () => {
  const places = [
    [0, 0],
    [10, 0],
    [0, 10],
  ];
  const box = [0, 0, 200, 100];
  assert.equal(String(fit(places, box)), "50,100,150,100,50,0");
  assert.equal(String(fit([[3, 3]], box)), "100,50");
});

test("an edited map stays where it was", () => {
  const box = [10, 10, 210, 90];
  const places = [
    [10, 90],
    [200, 10],
  ];
  // It would be larger if it had to fill the box again.
  assert.equal(String(putOnMap(places, box, 100)), "10,10,200,90");
  places.push([300, 20]);
  assert.deepEqual(putOnMap(places, box, 100), fit(places, box));
});

test("written places are read as the same picture", () => {
  const at = [
    [10, 10],
    [210, 90],
    [50, 30],
  ];
  assert.deepEqual(
    fit(read(formatPlaces(at, 100)).places, [10, 10, 210, 90]),
    at,
  );
});

test("many dots are smaller, but still visible", () => {
  assert.equal(shrink(10, 80), 1);
  assert.equal(shrink(320, 80), 0.5);
  assert.ok(shrink(1e6, 80) > 0.1);
});
