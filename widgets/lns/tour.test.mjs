// Created in December 2026. The page itself is tested in
// `tests/browser/test_lns_widget.py`.
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  cityTowards,
  edgesOf,
  isTour,
  nearestCities,
  randomCities,
  randomNumbers,
  randomTour,
  swings,
  tourLength,
} from "./tour.js";

const SQUARE = [[0, 0], [100, 0], [100, 100], [0, 100]]; // prettier-ignore
const keys = (edges) => edges.map((e) => [...e].sort().join("-")).sort();

test("a seed always gives the same map", () => {
  const make = () => randomCities(80, randomNumbers(7));
  assert.deepEqual(make(), make());
  assert.notDeepEqual(make(), randomCities(80, randomNumbers(8)));
});

test("more cities than fit with the usual distance are no endless loop", () => {
  assert.equal(randomCities(2000, randomNumbers(1)).length, 2000);
});

test("the length includes the way back", () => {
  assert.equal(tourLength(SQUARE, [0, 1, 2, 3]), 400);
  assert.equal(tourLength(SQUARE, [0, 2, 1, 3]), 482);
});

test("only complete tours count, whatever changed code may print", () => {
  assert.ok(isTour([2, 0, 1], 3));
  for (const wrong of [[0, 1], [0, 1, 1], [0, 1, 3], [0, 1, "2"], 7, null])
    assert.ok(!isTour(wrong, 3), JSON.stringify(wrong));
});

test("neighborhoods start with the closest city", () => {
  assert.deepEqual(nearestCities(SQUARE, [90, 20], 2), [1, 2]);
});

test("arrow keys walk over the map and stop at its border", () => {
  assert.equal(cityTowards(SQUARE, 0, "ArrowRight"), 1);
  assert.equal(cityTowards(SQUARE, 1, "ArrowDown"), 2);
  assert.equal(cityTowards(SQUARE, 0, "ArrowLeft"), 0);
});

test("swinging edges turn any tour into any other", () => {
  // The animation must end with exactly the new tour, so replay it.
  const random = randomNumbers(3);
  for (let count = 3; count < 60; count++) {
    const [before, after] = [
      randomTour(count, random),
      randomTour(count, random),
    ];
    const edges = keys(edgesOf(before));
    for (const { pivot, from, to } of swings(before, after)) {
      const [old] = keys([[pivot, from]]);
      assert.ok(edges.includes(old), `${old} was not there`);
      edges.splice(edges.indexOf(old), 1, ...keys([[pivot, to]]));
    }
    assert.deepEqual(edges.sort(), keys(edgesOf(after)));
  }
});

test("a reversed tour is the same one", () => {
  assert.deepEqual(swings([0, 1, 2, 3], [3, 2, 1, 0]), []);
});
