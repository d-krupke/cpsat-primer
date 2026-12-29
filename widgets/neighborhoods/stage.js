// Draws a problem and lets it break and grow again, created in December 2026.
//
// A problem lists its pieces, `{ key, tag, attrs, items, at, z }`. A piece breaks
// when one of its `items` is free (with `all`, when all of them are). Pieces with
// the same key are the same thing before and after a move and only change their
// attributes. `stays: true` is for a piece that is only marked as free, but never
// breaks. An attribute `data-tip` explains a piece to the pointer. The nearer to
// the click, the earlier something happens. `widget.js` decides when.
import { explain } from "../cpsat/tooltip.js";
import { exact } from "./geometry.js";

const SVG = "http://www.w3.org/2000/svg";
const [BREAK, GROW, HOLD, SPREAD] = [230, 380, 260, 260]; // milliseconds
const isStill = matchMedia("(prefers-reduced-motion: reduce)");

function create({ tag, attrs, text, children = [] }) {
  const element = document.createElementNS(SVG, tag);
  update(element, { attrs, text });
  element.append(...children.map(create));
  return element;
}
function update(element, { attrs, text }) {
  for (const [name, value] of Object.entries(attrs))
    if (element.getAttribute(name) !== String(value))
      element.setAttribute(name, value);
  if (text !== undefined) element.textContent = text;
}

export function createStage(svg) {
  let layers;
  let shown = new Map(); // key -> { piece, element }
  let broken = Promise.resolve();
  let lost = new Set(); // keys that the current move has destroyed
  let origin = [0, 0];
  explain(svg);

  const breaks = ({ items = [], all }, free) =>
    items.length > 0 &&
    (all ? items.every((i) => free.has(i)) : items.some((i) => free.has(i)));
  const delay = (piece) =>
    Math.min(1, exact(piece.at ?? origin, origin) / 300) * SPREAD;
  const show = (piece) => {
    const element = create(piece);
    layers[piece.z ?? 1].append(element);
    shown.set(piece.key, { piece, element });
    return element;
  };

  function reset(problem, state, [width, height]) {
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    layers = [0, 1, 2, 3].map(() => create({ tag: "g", attrs: {} }));
    svg.replaceChildren(...layers);
    shown = new Map();
    lost = new Set();
    problem.pieces(state).forEach(show);
  }

  function mark(ids) {
    const free = new Set(ids);
    for (const { piece, element } of shown.values())
      element.classList.toggle("free", breaks(piece, free));
  }

  /** Break what is free; `remaining` pieces only change until all is rebuilt. */
  function destroy(ids, point, remaining = []) {
    const free = new Set(ids);
    origin = point;
    const ends = [];
    for (const [key, { piece, element }] of shown) {
      if (!breaks(piece, free)) continue;
      if (piece.stays) {
        element.classList.add("free");
        continue;
      }
      shown.delete(key);
      lost.add(key);
      element.classList.remove("free");
      element.classList.add("old");
      if (isStill.matches) {
        element.remove();
        continue;
      }
      const animation = element.animate(
        [
          { transform: "scale(1)", opacity: 1 },
          { transform: "scale(0.05)", opacity: 0.2 },
        ],
        {
          duration: BREAK,
          delay: delay(piece) / 2,
          easing: "ease-in",
          fill: "both",
        },
      );
      ends.push(animation.finished.then(() => element.remove()));
    }
    broken = Promise.all(ends);
    for (const piece of remaining) {
      const { element } = shown.get(piece.key);
      element.classList.add("less");
      update(element, { attrs: { width: piece.attrs.width } });
    }
  }

  async function build(problem, state) {
    const [before, own] = [broken, layers];
    const wasLost = lost;
    lost = new Set();
    await before;
    if (own !== layers) return; // another problem has begun meanwhile
    const pieces = problem.pieces(state);
    const keys = new Set(pieces.map(({ key }) => key));
    for (const [key, { element }] of shown)
      if (!keys.has(key)) {
        element.remove();
        shown.delete(key);
      }
    const ends = [];
    for (const piece of pieces) {
      const old = shown.get(piece.key);
      if (old) {
        const isFree = old.element.classList.contains("free");
        update(old.element, piece);
        old.element.classList.toggle("free", isFree);
        old.piece = piece;
        continue;
      }
      const element = show(piece);
      if (isStill.matches) continue;
      const isNew = !wasLost.has(piece.key);
      if (isNew) element.classList.add("new");
      const isLine = piece.tag === "line";
      if (isLine) {
        element.setAttribute("pathLength", 1);
        element.style.strokeDasharray = "1 2";
      }
      const steps = isLine
        ? [{ strokeDashoffset: 1.05 }, { strokeDashoffset: 0 }]
        : [
            { transform: "scale(0)", opacity: 0 },
            { transform: "scale(1.12)", opacity: 1, offset: 0.7 },
            { transform: "scale(1)", opacity: 1 },
          ];
      const animation = element.animate(steps, {
        duration: GROW,
        delay: delay(piece),
        easing: "ease-out",
        fill: "both",
      });
      ends.push(
        animation.finished.then(async () => {
          animation.cancel();
          element.style.strokeDasharray = "";
          await new Promise((resolve) => setTimeout(resolve, HOLD));
          element.classList.remove("new");
        }),
      );
    }
    await Promise.all(ends);
  }

  /** Where a pointer is in the units of the problem. */
  function locate({ clientX, clientY }) {
    const { x, y } = new DOMPoint(clientX, clientY).matrixTransform(
      svg.getScreenCTM().inverse(),
    );
    return [x, y];
  }

  /** A ring that shows where the keyboard is, or nothing. */
  let ring;
  function aim(point) {
    ring?.remove();
    if (!point) return;
    const attrs = { class: "aim", cx: point[0], cy: point[1], r: 16 };
    layers[3].append((ring = create({ tag: "circle", attrs })));
  }

  /** The box that the reader draws, or nothing. */
  let frame;
  function outline(box) {
    frame?.remove();
    if (!box) return;
    const [x1, y1, x2, y2] = box;
    const attrs = {
      class: "box",
      x: x1,
      y: y1,
      width: x2 - x1,
      height: y2 - y1,
    };
    layers[3].append((frame = create({ tag: "rect", attrs })));
  }
  return { reset, mark, destroy, build, locate, aim, outline };
}
