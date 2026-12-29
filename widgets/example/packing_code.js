// Rectangles and container in the code of the packing example, created in December
// 2026. The code is the only place where they are stored: `packing_view.js` shows
// what it finds there, and writes the changes of the reader back.
const SIDE = String.raw`\s*width: (\d+),\s*height: (\d+)`;
const RECTANGLE = new RegExp(`\\{${SIDE},\\s*value: (\\d+),?\\s*\\}`, "g");
const RECTANGLES = /(const rectangles = \[)([^\]]*)(\];)/;
const CONTAINER = new RegExp(`const container = \\{${SIDE},?\\s*\\};`);
const ROTATED = /^const rotated = .*;\n/m;
const FIXED = "rotated.forEach((x) => model.add(x.eq(0)));\n";

/**
 * { rectangles: [{ width, height, value }], container, mayRotate }, or `undefined`
 * if somebody has written the code in another way.
 */
export function readPacking(code) {
  const inside = code.match(RECTANGLES)?.[2];
  const container = code.match(CONTAINER);
  if (inside === undefined || !container || !ROTATED.test(code)) return;
  if (inside.replace(RECTANGLE, "").replace(/[\s,]/g, "")) return;
  const [columns, rows] = container.slice(1).map(Number);
  const rectangles = [...inside.matchAll(RECTANGLE)].map((match) => {
    const [width, height, value] = match.slice(1).map(Number);
    return { width, height, value };
  });
  const sides = rectangles.flatMap(({ width, height }) => [width, height]);
  if (Math.min(columns, rows, ...sides) < 1) return;
  return {
    rectangles,
    container: { width: columns, height: rows },
    mayRotate: !code.includes(FIXED),
  };
}

/** Replace all of it in code that `readPacking` understands. */
export function writePacking(code, { rectangles, container, mayRotate }) {
  const lines = rectangles.map(
    ({ width, height, value }) =>
      `  { width: ${width}, height: ${height}, value: ${value} },\n`,
  );
  const { width, height } = container;
  return code
    .replace(RECTANGLES, `$1\n${lines.join("")}$3`)
    .replace(
      CONTAINER,
      `const container = { width: ${width}, height: ${height} };`,
    )
    .replace(FIXED, "")
    .replace(ROTATED, (line) => line + (mayRotate ? "" : FIXED));
}
