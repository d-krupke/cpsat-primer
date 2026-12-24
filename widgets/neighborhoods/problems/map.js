// A map of areas and how districts can begin on it, created in December 2026.
import { exact, integer, range, voronoi } from "../geometry.js";

/** Areas around places, and `beside`: the neighbors of every area. */
export function createMap(places, box) {
  const cells = voronoi(places, box);
  const edges = cells.flatMap(({ corners, behind }, a) =>
    behind
      .map((b, k) => ({
        a,
        b,
        from: corners[k],
        to: corners[(k + 1) % corners.length],
      }))
      .filter(({ b }) => b > a)
      .map((edge) => ({
        ...edge,
        length: Math.round(exact(edge.from, edge.to)),
      }))
      // Areas that only touch at a corner are no neighbors.
      .filter(({ length }) => length > 0),
  );
  const beside = range(places.length).map(() => []);
  for (const { a, b } of edges) {
    beside[a].push(b);
    beside[b].push(a);
  }
  return { places, cells, edges, beside };
}

/** The areas that are reachable from the first one of `own` within them. */
export function reachable(beside, own) {
  const allowed = new Set(own);
  const found = new Set(own.slice(0, 1));
  for (const c of found)
    for (const b of beside[c]) if (allowed.has(b)) found.add(b);
  return found;
}

/** The district of every area, grown in random directions from the `starts`. */
export function grow(beside, starts, random) {
  const district = beside.map(() => -1);
  starts.forEach((c, d) => (district[c] = d));
  while (district.includes(-1)) {
    const c = integer(random, 0, beside.length - 1);
    const open = beside[c].filter((other) => district[other] < 0);
    if (district[c] >= 0 && open.length)
      district[open[integer(random, 0, open.length - 1)]] = district[c];
  }
  return district;
}

/** Some areas that are far away from each other. */
export function spread(places, count, random) {
  const starts = [integer(random, 0, places.length - 1)];
  while (starts.length < count) {
    const far = places.map((p) =>
      Math.min(...starts.map((c) => exact(p, places[c]))),
    );
    starts.push(far.indexOf(Math.max(...far)));
  }
  return starts;
}
