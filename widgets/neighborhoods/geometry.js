// Helpers for points [x, y], random problems, and answers, created in December 2026.
export const exact = ([x1, y1], [x2, y2]) => Math.hypot(x1 - x2, y1 - y2);
export const distance = (a, b) => Math.round(exact(a, b));
export const range = (n) => Array.from({ length: n }, (_, i) => i);
export const total = (list, of = (x) => x) =>
  list.reduce((sum, x) => sum + of(x), 0);

/** Numbers from 0 to 1, the same ones for the same seed. */
export function randomNumbers(seed) {
  let state = (seed % 2147483646) + 1;
  return () => (state = (state * 48271) % 2147483647) / 2147483647;
}

export const integer = (random, low, high) =>
  low + Math.floor(random() * (high - low + 1));

export function shuffled(list, random) {
  const result = [...list];
  for (let i = result.length - 1; i > 0; i--) {
    const j = integer(random, 0, i);
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

/** Points with some distance to each other, `[left, top, right, bottom]`. */
export function scatter(count, random, [x1, y1, x2, y2], gap) {
  const points = [];
  while (points.length < count) {
    const point = [integer(random, x1, x2), integer(random, y1, y2)];
    if (points.every((other) => exact(other, point) >= gap)) points.push(point);
    else gap *= 0.999;
  }
  return points;
}

/** The ids of the `count` nearest of `items` ({ id, at }), nearest first. */
export const nearest = (items, point, count) =>
  items
    .map((item) => [exact(item.at, point), item.id])
    .sort(([a], [b]) => a - b)
    .slice(0, count)
    .map(([, id]) => id);

/** Whether something is a list, of a given length if there is one. */
export const isListOf = (list, length, isRight) =>
  Array.isArray(list) &&
  list.length === (length ?? list.length) &&
  list.every(isRight);
export const isIndex = (i, count) => Number.isInteger(i) && i >= 0 && i < count;

const DIRECTIONS = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, -1],
  ArrowDown: [0, 1],
};
/** The next of `points` in the direction of an arrow key, or `from` itself. */
export function towards(points, from, key) {
  const [dx, dy] = DIRECTIONS[key];
  let [best, least] = [from, Infinity];
  for (const point of points) {
    const [x, y] = [point[0] - from[0], point[1] - from[1]];
    const ahead = x * dx + y * dy;
    const aside = Math.abs(x * dy) + Math.abs(y * dx);
    // What is more to the side than ahead belongs to another key.
    if (ahead <= 0.01 || aside > ahead) continue;
    if (ahead + 2 * aside < least) [best, least] = [point, ahead + 2 * aside];
  }
  return best;
}

/** Twice the signed area. */
export const turn = ([ax, ay], [bx, by], [cx, cy]) =>
  (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);

/**
 * The cells of a Voronoi diagram in a box: per point the corners, and for every
 * side the neighbor behind it (-1 at the border).
 */
export function voronoi(points, [x1, y1, x2, y2]) {
  return points.map((p, i) => {
    let corners = [
      [x1, y1],
      [x2, y1],
      [x2, y2],
      [x1, y2],
    ];
    let behind = [-1, -1, -1, -1];
    points.forEach((q, j) => {
      if (i === j) return;
      const side = ([x, y]) =>
        (x - (p[0] + q[0]) / 2) * (q[0] - p[0]) +
        (y - (p[1] + q[1]) / 2) * (q[1] - p[1]);
      const [kept, sides] = [[], []];
      corners.forEach((a, k) => {
        const b = corners[(k + 1) % corners.length];
        const [da, db] = [side(a), side(b)];
        const cut = () => {
          const t = da / (da - db);
          return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
        };
        if (da <= 0) {
          kept.push(a);
          sides.push(behind[k]);
          if (db > 0) {
            kept.push(cut());
            sides.push(j);
          }
        } else if (db <= 0) {
          kept.push(cut());
          sides.push(behind[k]);
        }
      });
      [corners, behind] = [kept, sides];
    });
    return { corners, behind };
  });
}
