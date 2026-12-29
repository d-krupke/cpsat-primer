// Created in December 2026: packing by hand, and its instances in the code.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runCode, skip } from "../cpsat/testing.mjs";
import { readPacking, writePacking } from "./packing_code.js";
import { PRESETS, randomRectangles } from "./packing_instances.js";
import { layoutOf } from "./packing_layout.js";
import * as state from "./packing_state.js";

const file = new URL("code/packing_with_rotations.js", import.meta.url);
const code = readFileSync(file, "utf8");
const instance = readPacking(code);
const [, squares] = PRESETS.squares;

test("the code has the preset of the text", () => {
  assert.deepEqual(instance, PRESETS.text[1]);
});

test("instances survive the way through the code", () => {
  for (const [, preset] of Object.values(PRESETS))
    for (const mayRotate of [true, false]) {
      const wanted = { ...preset, mayRotate };
      const written = writePacking(code, wanted);
      assert.deepEqual(readPacking(written), wanted);
      // Going back leaves no traces, so the code counts as unchanged again.
      assert.equal(writePacking(written, instance), code);
    }
});

test("code that is written differently is not touched", () => {
  const change = (from, to) => readPacking(code.replace(from, to));
  assert.equal(change("width: 2,", "width: 1 + 1,"), undefined);
  assert.equal(change("const container", "let container"), undefined);
  assert.equal(change("width: 2,", "width: 0,"), undefined);
  assert.equal(change("const rotated =", "const turned ="), undefined);
});

test("rectangles stay in the container, on whole numbers", () => {
  const place = { isRotated: false };
  const at = (x, y) => state.placeAt(instance, 1, place, { x, y });
  assert.deepEqual(at(2.4, 3.6), { isRotated: false, x: 2, y: 4 });
  assert.deepEqual(at(99, -5), { isRotated: false, x: 6, y: 0 });
  const flat = { ...instance, container: { width: 10, height: 4 } };
  assert.equal(state.placeAt(flat, 1, place, { x: 0, y: 0 }), undefined);
  // Turned, 5 x 4 fits, but at x = 6 only after moving it to the left.
  const turned = state.turn(flat, 1, { isRotated: false, x: 6, y: 0 });
  assert.deepEqual(turned, { isRotated: true, x: 5, y: 0 });
});

test("only rectangles that share an area overlap", () => {
  const overlaps = (x) =>
    state.findOverlaps(instance, [
      { isRotated: false, x: 0, y: 0 },
      { isRotated: false, x, y: 0 },
    ]);
  assert.deepEqual([...overlaps(1)], [0, 1]);
  assert.deepEqual([...overlaps(2)], []);
});

test("changes of the container or the rule unpack what is not allowed", () => {
  const places = [
    { isRotated: true, x: 0, y: 0 },
    { isRotated: false, x: 6, y: 5 },
  ];
  assert.deepEqual(state.keepAllowed(instance, places), places);
  const small = { ...instance, container: { width: 9, height: 10 } };
  assert.deepEqual(state.keepAllowed(small, places)[1], { isRotated: false });
  const fixed = { ...instance, mayRotate: false };
  assert.deepEqual(state.keepAllowed(fixed, places)[0], { isRotated: false });
});

test("a free place overlaps nothing and turns only if allowed", () => {
  let places = state.emptyPlaces(squares);
  for (const i of places.keys())
    places = places.with(i, state.findFree(squares, places, i) ?? places[i]);
  assert.ok(state.packedCount(places) >= 3);
  assert.equal(state.findOverlaps(squares, places).size, 0);
  const flat = { ...instance, container: { width: 3, height: 2 } };
  const empty = state.emptyPlaces(flat);
  assert.equal(state.findFree(flat, empty, 0).isRotated, true);
  const fixed = { ...flat, mayRotate: false };
  assert.equal(state.findFree(fixed, empty, 0), undefined);
});

test("random rectangles fit one by one but not all together", () => {
  for (const [width, height] of [
    [10, 10],
    [1, 1],
    [100, 3],
  ]) {
    const rectangles = randomRectangles({ width, height });
    assert.ok(rectangles.length <= state.MAX_RECTANGLES);
    assert.ok(rectangles.every((r) => r.width <= width && r.height <= height));
    const area = rectangles.reduce((sum, r) => sum + r.width * r.height, 0);
    assert.ok(area > width * height);
  }
});

test("the layout keeps everything inside and nothing covers the container", () => {
  for (const [, preset] of Object.values(PRESETS))
    for (const width of [330, 660]) {
      const places = state.emptyPlaces(preset);
      const layout = layoutOf(preset, places, width);
      const { cell, container, slots, height } = layout;
      preset.rectangles.forEach((r, i) => {
        const { x, y } = slots[i];
        assert.ok(x >= 0 && x + r.width * cell <= width);
        assert.ok(y + r.height * cell <= height);
        assert.ok(
          x >= container.x + container.width ||
            y >= container.y + container.height,
        );
      });
      const packed = places.with(0, { isRotated: true, x: 0, y: 0 });
      assert.deepEqual(layoutOf(preset, packed, width), layout);
    }
});

for (const [name, [, preset]] of Object.entries(PRESETS))
  test(`CP-SAT packs the preset ${name}`, { skip }, async () => {
    const print = console.log;
    console.log = () => {};
    const { packings } = await runCode(writePacking(code, preset)).finally(
      () => (console.log = print),
    );
    const places = state.placesOf(preset, packings[0].boxes);
    const best = preset.rectangles.length - (name === "many" ? 1 : 0);
    assert.equal(state.packedCount(places), best);
    assert.equal(state.findOverlaps(preset, places).size, 0);
  });

test(
  "without rotations, CP-SAT leaves out what only fits rotated",
  { skip },
  async () => {
    const flat = { ...instance, container: { width: 10, height: 2 } };
    const packed = async (mayRotate) => {
      const { packings } = await runCode(
        writePacking(code, { ...flat, mayRotate }),
      );
      return packings[0].boxes.filter((box) => box.isPacked).length;
    };
    assert.deepEqual([await packed(true), await packed(false)], [1, 0]);
  },
);
