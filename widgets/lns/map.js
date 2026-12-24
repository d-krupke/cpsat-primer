// The map with the animated tour, created in December 2026.
//
// A move shows what a large neighborhood search does: the connections around the
// click break away while the solver works, and as soon as it is done, the new
// ones are drawn from city to city.
import { add } from "../cpsat/svg.js";
import { shrink } from "../instances/places.js";
import { edgeKey, edgesOf, exact, HEIGHT, rebuild, WIDTH } from "./tour.js";

// Milliseconds
const BREAK = 220; // of one connection
const SPREAD = 80; // until the farthest one breaks, too
const DRAW = 520; // of all connections that are built
const HOLD = 180; // to see which ones are new

const USUAL = 80; // cities; with more, everything is drawn smaller

const limit = (share) => Math.min(1, Math.max(0, share));
const easeIn = (share) => share * share;
const easeOut = (share) => 1 - (1 - share) ** 2; // starts at once
const between = ([x1, y1], [x2, y2], share) => [
  x1 + share * (x2 - x1),
  y1 + share * (y2 - y1),
];
const isStill = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

function place(line, [x1, y1], [x2, y2]) {
  for (const [name, value] of Object.entries({ x1, y1, x2, y2 }))
    line.setAttribute(name, value);
}

export function createMap(svg) {
  svg.setAttribute("viewBox", `0 0 ${WIDTH} ${HEIGHT}`);
  let cities = []; // as places on the map
  let tour = [];
  let dots = [];
  let layer; // of the lines, below the cities
  let lines = new Map(); // from both cities to the line between them
  let finish; // ends the current animation at once
  let settled; // places the lines of an unfinished `build`
  let broken = Promise.resolve(); // when the last `destroy` is over
  let changes = 0; // to notice that something else has begun

  function connect(a, b) {
    const line = add(layer, "line", {});
    place(line, cities[a], cities[b]);
    lines.set(edgeKey(a, b), line);
    return line;
  }

  function disconnect(a, b) {
    const line = lines.get(edgeKey(a, b));
    lines.delete(edgeKey(a, b));
    return line;
  }

  /** Skip the rest of a move. */
  function stop() {
    finish?.();
    settled?.();
    settled = undefined;
    changes++;
  }

  /** Show another problem without any animation. */
  function reset(newCities, newTour, names) {
    stop();
    [cities, tour] = [newCities, newTour];
    svg.replaceChildren();
    svg.style.setProperty("--dot", shrink(cities.length, USUAL));
    layer = add(svg, "g", {});
    lines = new Map();
    for (const [a, b] of edgesOf(tour)) connect(a, b);
    dots = cities.map(([cx, cy]) => add(svg, "circle", { cx, cy }));
    names?.forEach((name, i) => (add(dots[i], "title", {}).textContent = name));
  }

  /** Let the connections of the `free` cities break, first at the first city. */
  function destroy(free) {
    stop();
    const center = cities[free[0]];
    const breaking = rebuild(tour, tour, free).removed.map(([a, b]) => {
      const middle = between(cities[a], cities[b], 0.5);
      const far = Math.min(1, exact(center, middle) / (WIDTH / 2));
      const ends = [cities[a], cities[b]];
      return { line: disconnect(a, b), ends, middle, wait: SPREAD * far };
    });
    const remove = () => breaking.forEach(({ line }) => line.remove());
    if (isStill()) return remove();
    for (const { line } of breaking) line.classList.add("old");
    /** Both ends let go, and the line shrinks into its middle. */
    const draw = (time) => {
      for (const { line, ends, middle, wait } of breaking) {
        const share = easeIn(limit((time - wait) / BREAK));
        place(line, ...ends.map((end) => between(end, middle, share)));
        line.style.opacity = 1 - share;
      }
    };
    broken = animate(BREAK + SPREAD, draw, remove);
  }

  /**
   * Build what a tour needs after `destroy(free)`, or whatever is different from
   * the last tour. Resolves when it is there.
   */
  async function build(newTour, free) {
    const { removed, paths } = rebuild(tour, newTour, free);
    const old = new Set(removed.map(([a, b]) => edgeKey(a, b)));
    for (const [a, b] of removed) disconnect(a, b)?.remove();
    tour = newTour;
    const drawing = paths.flatMap((path) => {
      let length = 0;
      const parts = path.slice(1).map((city, i) => {
        const ends = [cities[path[i]], cities[city]];
        const begin = length;
        length += exact(...ends);
        const line = connect(path[i], city);
        const isSame = old.has(edgeKey(path[i], city));
        return { line, isSame, ends, begin, end: length };
      });
      return parts.map((part) => ({ ...part, length }));
    });
    if (!drawing.length || isStill()) return;

    for (const { line, isSame } of drawing)
      line.classList.add(isSame ? "same" : "new");
    /** One pen per path; all of them arrive at the same time. */
    const draw = (time) => {
      const share = easeOut(limit(time / DRAW));
      for (const { line, ends, begin, end, length } of drawing) {
        const own = limit((share * length - begin) / (end - begin || 1e-9));
        place(line, ends[0], between(...ends, own));
      }
    };
    const settle = () => {
      for (const { line, ends } of drawing) {
        place(line, ...ends);
        line.classList.remove("same", "new");
      }
    };
    draw(0); // hides the lines until everything is broken
    settled = settle;
    const own = changes;
    await broken;
    if (own === changes) await animate(DRAW + HOLD, draw, settle);
  }

  /** Resolves at the end, or when `finish` is called earlier. */
  function animate(duration, draw, settle) {
    return new Promise((resolve) => {
      let frame;
      const start = performance.now();
      const end = () => {
        cancelAnimationFrame(frame);
        if (finish === end) finish = undefined;
        settle();
        resolve();
      };
      finish = end;
      const next = (now) => {
        const time = now - start;
        if (time >= duration) return end();
        draw(time);
        frame = requestAnimationFrame(next);
      };
      frame = requestAnimationFrame(next);
    });
  }

  /** Mark cities and all connections of the tour that they would lose. */
  function mark(free, center) {
    const isFree = new Set(free);
    dots.forEach((dot, city) => {
      dot.classList.toggle("free", isFree.has(city));
      dot.classList.toggle("center", city === center);
    });
    for (const [a, b] of edgesOf(tour))
      lines
        .get(edgeKey(a, b)) // nothing while it is destroyed
        ?.classList.toggle("free", isFree.has(a) || isFree.has(b));
  }

  /** Where on the map a pointer is. */
  function locate({ clientX, clientY }) {
    const box = svg.getBoundingClientRect();
    return [
      ((clientX - box.left) / box.width) * WIDTH,
      ((clientY - box.top) / box.height) * HEIGHT,
    ];
  }

  return { reset, destroy, build, mark, locate };
}
