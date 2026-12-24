// Tours through cities without anything to look at, created in December 2026.
// A tour is a list of all city numbers, a city is a place [x, y] on the map.
export const WIDTH = 1000;
export const HEIGHT = 560;
export const BORDER = 22;
const GAP = 38; // between two cities, so that every one can be clicked

/** Numbers from 0 to 1 that are the same for everybody with the same seed. */
export function randomNumbers(seed) {
  let state = (Math.floor(Math.abs(seed)) % 2147483646) + 1;
  return () => (state = (state * 48271) % 2147483647) / 2147483647;
}

export function randomCities(count, random) {
  const between = (end) => Math.round(BORDER + random() * (end - 2 * BORDER));
  const cities = [];
  let gap = GAP;
  while (cities.length < count) {
    const place = [between(WIDTH), between(HEIGHT)];
    if (cities.every((city) => distance(city, place) >= gap))
      cities.push(place);
    else gap *= 0.999; // always finds a place in the end
  }
  return cities;
}

export function randomTour(count, random) {
  const tour = Array.from({ length: count }, (_, city) => city);
  for (let i = count - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [tour[i], tour[j]] = [tour[j], tour[i]];
  }
  return tour;
}

/** A better start: always go to the nearest city that is left. */
export function greedyTour(cities) {
  const left = new Set(cities.keys());
  const tour = [];
  let city = 0;
  while (left.delete(city)) {
    tour.push(city);
    let least = Infinity;
    for (const other of left) {
      const far = exact(cities[tour.at(-1)], cities[other]);
      if (far < least) [city, least] = [other, far];
    }
  }
  return tour;
}

/** Whole numbers like in `move.js`, so that both agree on what is shorter. */
export const distance = ([x1, y1], [x2, y2]) =>
  Math.round(Math.hypot(x1 - x2, y1 - y2));

export const edgesOf = (tour) =>
  tour.map((city, i) => [city, tour[(i + 1) % tour.length]]);

export const tourLength = (cities, tour) =>
  edgesOf(tour).reduce(
    (sum, [a, b]) => sum + distance(cities[a], cities[b]),
    0,
  );

export const isTour = (tour, count) =>
  Array.isArray(tour) &&
  tour.length === count &&
  new Set(tour).size === count &&
  tour.every((city) => Number.isInteger(city) && city >= 0 && city < count);

/** The numbers of the `count` cities closest to a place, closest first. */
export function nearestCities(cities, place, count) {
  const order = cities.map((city, i) => [exact(city, place), i]);
  order.sort(([a, i], [b, j]) => a - b || i - j);
  return order.slice(0, count).map(([, i]) => i);
}

/** The distance to draw with, not to calculate the length of a tour. */
export const exact = ([x1, y1], [x2, y2]) => Math.hypot(x1 - x2, y1 - y2);

const DIRECTIONS = {
  ArrowRight: [1, 0],
  ArrowLeft: [-1, 0],
  ArrowDown: [0, 1],
  ArrowUp: [0, -1],
};

/** The next city for an arrow key, or the same one at the border of the map. */
export function cityTowards(cities, from, key) {
  const [dx, dy] = DIRECTIONS[key];
  const [x, y] = cities[from];
  let best = from;
  let least = Infinity;
  cities.forEach(([cx, cy], city) => {
    const ahead = (cx - x) * dx + (cy - y) * dy;
    const aside = Math.abs((cx - x) * dy) + Math.abs((cy - y) * dx);
    if (ahead > 0 && ahead >= aside && ahead + 2 * aside < least)
      [best, least] = [city, ahead + 2 * aside];
  });
  return best;
}

/** The same text for both directions of a connection. */
export const edgeKey = (a, b) => (a < b ? `${a}-${b}` : `${b}-${a}`);

/**
 * How to turn one tour into another by destroying and rebuilding: `removed` are
 * all connections of the `free` cities and others that the new tour lacks. The
 * new connections form `paths`, lists of cities in the order of the new tour.
 */
export function rebuild(before, after, free) {
  const isFree = new Set(free);
  const missingIn = (tour) => {
    const keys = new Set(edgesOf(tour).map(([a, b]) => edgeKey(a, b)));
    return ([a, b]) =>
      isFree.has(a) || isFree.has(b) || !keys.has(edgeKey(a, b));
  };
  const removed = edgesOf(before).filter(missingIn(after));
  const edges = edgesOf(after);
  const isNew = edges.map(missingIn(before));
  // Start behind a kept connection, so that no path is cut at the list's end.
  const start = isNew.indexOf(false) + 1;
  const paths = [];
  let path;
  for (let i = 0; i < edges.length; i++) {
    const at = (start + i) % edges.length;
    const [from, to] = edges[at];
    if (!isNew[at]) path = undefined;
    else if (path) path.push(to);
    else paths.push((path = [from, to]));
  }
  return { removed, paths };
}
