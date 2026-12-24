// Created in December 2026. The page itself is tested in
// `tests/browser/test_lns_widget.py`.
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  cityTowards,
  edgesOf,
  greedyTour,
  isTour,
  nearestCities,
  randomCities,
  randomNumbers,
  randomTour,
  rebuild,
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

test("the better start always goes to the nearest city", () => {
  const places = [[0, 0], [9, 0], [2, 0], [5, 0], [2, 0]]; // prettier-ignore
  assert.deepEqual(greedyTour(places), [0, 2, 4, 3, 1]);
  assert.ok(isTour(greedyTour(randomCities(300, randomNumbers(2))), 300));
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

const pathEdges = (paths) =>
  paths.flatMap((path) => path.slice(1).map((city, i) => [path[i], city]));

test("removed connections and new paths turn any tour into any other", () => {
  // The animation must end with exactly the new tour, so replay it.
  const random = randomNumbers(3);
  for (let count = 3; count < 60; count++) {
    const [before, after, some] = [0, 0, 0].map(() =>
      randomTour(count, random),
    );
    const free = some.slice(0, count / 3);
    const { removed, paths } = rebuild(before, after, free);
    const gone = keys(removed);
    const kept = keys(edgesOf(before)).filter((key) => !gone.includes(key));
    const edges = [...kept, ...keys(pathEdges(paths))].sort();
    assert.deepEqual(edges, keys(edgesOf(after)));
  }
});

test("all connections of free cities are rebuilt, even the same ones", () => {
  // Readers see what the neighborhood is, also if nothing was better.
  const { removed, paths } = rebuild([0, 1, 2, 3, 4], [0, 1, 2, 3, 4], [0]);
  assert.deepEqual(keys(removed), ["0-1", "0-4"]);
  assert.deepEqual(paths, [[4, 0, 1]]); // not cut where the list ends
});

test("without free cities, a reversed tour is the same one", () => {
  const { removed, paths } = rebuild([0, 1, 2, 3], [3, 2, 1, 0], []);
  assert.deepEqual([removed, paths], [[], []]);
});
