// Rectangles to pack, created in December 2026. CP-SAT needs up to a few seconds
// for each of them with a single thread; many small rectangles take much longer.
import { MAX_RECTANGLES } from "./packing_state.js";

const make = (width, height, sizes) => ({
  container: { width, height },
  rectangles: sizes.map(([width, height]) => ({ width, height, value: 1 })),
  mayRotate: true,
});
const squares = [18, 15, 14, 10, 9, 8, 7, 4, 1].map((side) => [side, side]);

export const PRESETS = {
  text: [
    "Two rectangles, as in the text",
    make(10, 10, [
      [2, 3],
      [4, 5],
    ]),
  ],
  many: ["Nine equal rectangles", make(10, 10, Array(9).fill([3, 4]))],
  cut: [
    "Twelve pieces of a cut sheet",
    // prettier-ignore
    make(16, 12, [
      [5, 5], [4, 5], [3, 6], [6, 3], [3, 6], [6, 3],
      [5, 3], [5, 2], [5, 2], [5, 2], [5, 3], [5, 3],
    ]),
  ],
  squares: ["Nine squares without a gap", make(33, 32, squares)],
};

/** Rectangles with about 130 % of the container's area, so some are left over. */
export function randomRectangles({ width, height }, random = Math.random) {
  const side = (whole) => {
    const [least, most] = [0.2, 0.6].map((part) =>
      Math.max(1, Math.round(part * whole)),
    );
    return least + Math.floor(random() * (most - least + 1));
  };
  const rectangles = [];
  let missing = 1.3 * width * height;
  while (missing > 0 && rectangles.length < MAX_RECTANGLES) {
    const rectangle = { width: side(width), height: side(height), value: 1 };
    missing -= rectangle.width * rectangle.height;
    rectangles.push(rectangle);
  }
  return rectangles;
}
