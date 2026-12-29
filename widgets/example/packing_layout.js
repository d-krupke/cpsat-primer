// Where the container and the unpacked rectangles are drawn, created in December
// 2026. Unpacked rectangles have fixed places next to the container, or below it
// on phones, so packing one of them does not move the others.
import { isPacked, sizeOf } from "./packing_state.js";

const HEIGHT = 300; // of the container, at most, in pixels
const SPLIT = 520; // narrower than this, everything is below each other
const SPACE = 28; // between the container and the unpacked rectangles
const GAP = 7; // between two unpacked rectangles

/** { cell, height, container: { x, y, width, height }, slots: [{ x, y }] } */
export function layoutOf({ rectangles, container }, places, width) {
  const isWide = width >= SPLIT;
  const most = isWide ? 0.52 * width : width - 2;
  const cell = Math.min(most / container.width, HEIGHT / container.height);
  const size = {
    width: cell * container.width,
    height: cell * container.height,
  };
  const x = isWide ? 1 : (width - size.width) / 2;
  const left = isWide ? x + size.width + SPACE : 1;
  const top = isWide ? 1 : 1 + size.height + SPACE;

  const sizes = rectangles.map((rectangle, i) => {
    const place = isPacked(places[i]) ? { isRotated: false } : places[i];
    const { width, height } = sizeOf(rectangle, place);
    return { i, width: width * cell, height: height * cell };
  });
  sizes.sort((a, b) => b.height - a.height || b.width - a.width || a.i - b.i);
  const slots = [];
  let [atX, atY, row] = [left, top, 0];
  for (const { i, width: wide, height } of sizes) {
    if (atX > left && atX + wide > width - 1) {
      atX = left;
      atY += row + GAP;
      row = 0;
    }
    slots[i] = { x: atX, y: atY };
    atX += wide + GAP;
    row = Math.max(row, height);
  }
  return {
    cell,
    height: Math.max(1 + size.height, atY + row) + 1,
    container: { x, y: 1, ...size },
    slots,
  };
}
