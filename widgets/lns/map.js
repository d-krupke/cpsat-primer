// The map with the animated tour, created in December 2026.
//
// Every connection of the tour is a line that stays the same element for ever:
// for a new tour, it keeps one end and swings the other one to another city.
import { edgesOf, HEIGHT, swings, WIDTH } from "./tour.js";

const SVG = "http://www.w3.org/2000/svg";
const DURATION = 520; // milliseconds a line swings
const DELAY = 260; // between the first and the last line

function add(parent, name, attributes) {
  const element = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes))
    element.setAttribute(key, value);
  parent.append(element);
  return element;
}

/** Goes a little too far and comes back, like something that snaps in. */
function spring(share) {
  const rest = share - 1;
  return 1 + rest * rest * (2.4 * rest + 1.4);
}

const key = (a, b) => (a < b ? `${a}-${b}` : `${b}-${a}`);
const isStill = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

export function createMap(svg) {
  svg.setAttribute("viewBox", `0 0 ${WIDTH} ${HEIGHT}`);
  let cities = [];
  let tour = [];
  let dots = [];
  let lines = new Map(); // from both cities to the line between them
  let finish; // ends the current animation at once

  function setEnd(line, end, [x, y]) {
    line.setAttribute(`x${end}`, x);
    line.setAttribute(`y${end}`, y);
  }

  function place(line, a, b) {
    setEnd(line, 1, cities[a]);
    setEnd(line, 2, cities[b]);
  }

  /** Show another problem without any animation. */
  function reset(newCities, newTour) {
    finish?.();
    [cities, tour] = [newCities, newTour];
    svg.replaceChildren();
    lines = new Map(
      edgesOf(tour).map(([a, b]) => {
        const line = add(svg, "line", {});
        place(line, a, b);
        return [key(a, b), line];
      }),
    );
    dots = cities.map(([cx, cy]) => add(svg, "circle", { cx, cy }));
  }

  /** Swing to a new tour of the same cities; resolves when it is there. */
  function change(newTour) {
    finish?.();
    const moves = swings(tour, newTour).map(({ pivot, from, to }) => ({
      line: lines.get(key(pivot, from)),
      old: key(pivot, from),
      pivot,
      from,
      to,
    }));
    tour = newTour;
    for (const { old } of moves) lines.delete(old);
    for (const { line, pivot, to } of moves) lines.set(key(pivot, to), line);
    if (!moves.length) return Promise.resolve();
    const settle = () => {
      for (const { line, pivot, to } of moves) {
        place(line, pivot, to);
        line.classList.remove("moving");
      }
    };
    if (isStill()) {
      settle();
      return Promise.resolve();
    }
    return new Promise((resolve) => {
      let frame;
      finish = () => {
        cancelAnimationFrame(frame);
        finish = undefined;
        settle();
        resolve();
      };
      for (const { line } of moves) line.classList.add("moving");
      const start = performance.now();
      const draw = (now) => {
        const time = now - start;
        if (time >= DURATION + DELAY) return finish();
        moves.forEach(({ line, pivot, from, to }, i) => {
          const wait = (DELAY * i) / moves.length;
          const share = (time - wait) / DURATION;
          const at = spring(Math.min(1, Math.max(0, share)));
          const end = [0, 1].map(
            (axis) =>
              cities[from][axis] + at * (cities[to][axis] - cities[from][axis]),
          );
          setEnd(line, 1, cities[pivot]);
          setEnd(line, 2, end);
        });
        frame = requestAnimationFrame(draw);
      };
      frame = requestAnimationFrame(draw);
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
        .get(key(a, b))
        .classList.toggle("free", isFree.has(a) || isFree.has(b));
  }

  /** Where on the map a pointer is. */
  function locate({ clientX, clientY }) {
    const box = svg.getBoundingClientRect();
    return [
      ((clientX - box.left) / box.width) * WIDTH,
      ((clientY - box.top) / box.height) * HEIGHT,
    ];
  }

  return { reset, change, mark, locate };
}
