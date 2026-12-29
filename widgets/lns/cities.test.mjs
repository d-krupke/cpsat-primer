// Created in December 2026. What files may look like is tested in
// `../instances/places.test.mjs`.
import assert from "node:assert/strict";
import { test } from "node:test";
import { CAPITALS } from "./capitals.js";
import { formatCities, randomProblem, readCities } from "./cities.js";
import { distance, HEIGHT, randomNumbers, tourLength, WIDTH } from "./tour.js";

test("the text of random cities gives the same problem", () => {
  const problem = randomProblem(80, randomNumbers(7));
  const again = readCities(formatCities(problem));
  const tour = problem.cities.map((_, i) => i);
  assert.equal(
    tourLength(again.cities, tour),
    tourLength(problem.cities, tour),
  );
});

test("the capitals have real distances and are on the map", () => {
  const { cities, at, names } = readCities(CAPITALS);
  const between = (a, b) =>
    distance(cities[names.indexOf(a)], cities[names.indexOf(b)]);
  const real = [
    ["Berlin", "Paris", 878],
    ["Paris", "Vienna", 1034],
    ["Madrid", "Lisbon", 503],
    ["Reykjavik", "Dublin", 1495],
  ];
  for (const [a, b, kilometers] of real)
    assert.ok(Math.abs(between(a, b) / kilometers - 1) < 0.04, `${a} to ${b}`);
  assert.ok(at.every(([x, y]) => x > 0 && x < WIDTH && y > 0 && y < HEIGHT));
  assert.ok(at[names.indexOf("Oslo")][1] < at[names.indexOf("Rome")][1]);
});
