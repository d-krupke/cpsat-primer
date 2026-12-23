// Tours through cities without anything to look at, created in December 2026.
// A tour is a list of all city numbers, a city is a place [x, y] on the map.
export const WIDTH = 1000;
export const HEIGHT = 560;
const BORDER = 22;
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

const exact = ([x1, y1], [x2, y2]) => Math.hypot(x1 - x2, y1 - y2);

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

const edgeKey = ([a, b]) => (a < b ? `${a}-${b}` : `${b}-${a}`);

/**
 * How to turn one tour into another: every removed edge keeps the city `pivot`
 * and swings from the city `from` to `to`. Every city loses as many edges as it
 * gets, so removed and added edges take turns along closed walks.
 */
export function swings(before, after) {
  const [old, next] = [before, after].map(
    (tour) => new Map(edgesOf(tour).map((edge) => [edgeKey(edge), edge])),
  );
  const only = (edges, others) =>
    [...edges].filter(([key]) => !others.has(key)).map(([, edge]) => edge);
  const removed = only(old, next);
  const waiting = new Map(); // the added edges of every city
  for (const edge of only(next, old))
    for (const city of edge)
      waiting.set(city, [...(waiting.get(city) ?? []), edge]);
  const leaving = new Map(); // the removed edges of every city
  for (const edge of removed)
    for (const city of edge)
      leaving.set(city, [...(leaving.get(city) ?? []), edge]);
  const other = ([a, b], city) => (a === city ? b : a);
  const partner = (from, to, city, edge) =>
    to.get(city)[from.get(city).indexOf(edge)];

  const result = [];
  const done = new Set();
  for (const first of removed) {
    let edge = first;
    let pivot = first[1];
    while (!done.has(edge)) {
      done.add(edge);
      const added = partner(leaving, waiting, pivot, edge);
      const to = other(added, pivot);
      result.push({ pivot, from: other(edge, pivot), to });
      edge = partner(waiting, leaving, to, added);
      pivot = other(edge, to);
    }
  }
  return result;
}
