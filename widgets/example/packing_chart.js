// Rectangles in their container, created in December 2026.
import { add } from "../cpsat/svg.js";

export function drawPacking(svg, { packings: [packing] }, width) {
  const { boxes, width: columns, height: rows } = packing;
  const cell = Math.min((width - 2) / columns, 300 / rows);
  const left = (width - cell * columns) / 2;
  const height = cell * rows + 2;
  const size = { width: cell * columns, height: cell * rows };
  add(svg, "rect", { class: "container", x: left, y: 1, ...size });
  if (cell >= 8) {
    for (let i = 1; i < columns; i++) {
      const x = left + i * cell;
      add(svg, "line", { class: "grid", x1: x, x2: x, y1: 1, y2: height - 1 });
    }
    for (let i = 1; i < rows; i++) {
      const y = 1 + i * cell;
      const ends = { x1: left, x2: left + cell * columns };
      add(svg, "line", { class: "grid", ...ends, y1: y, y2: y });
    }
  }
  boxes.forEach((box, i) => {
    if (!box.isPacked) return;
    const place = {
      x: left + box.x * cell,
      y: 1 + (rows - box.y - box.height) * cell, // (0, 0) is the bottom left
      width: box.width * cell,
      height: box.height * cell,
    };
    add(svg, "rect", { "data-key": i, class: "bar machine-0", ...place });
    if (Math.min(place.width, place.height) < 18) return;
    const center = {
      x: place.x + place.width / 2,
      y: place.y + place.height / 2,
    };
    add(svg, "text", { class: "inside", ...center }, String(i));
  });
  svg.setAttribute("aria-label", packingCaption({ packings: [packing] }));
  return height;
}

export function packingCaption({ packings: [{ boxes }] }) {
  const packed = boxes.filter(({ isPacked }) => isPacked).length;
  return `${packed} of ${boxes.length} rectangles are packed.`;
}
