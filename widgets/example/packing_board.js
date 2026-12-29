// The drawing in which rectangles are packed, created in December 2026. It only
// knows places; `packing_view.js` decides what happens to them.
import { enableDragging } from "../cpsat/drag.js";
import { add } from "../cpsat/svg.js";
import { explain } from "../cpsat/tooltip.js";
import { layoutOf } from "./packing_layout.js";
import { findOverlaps, isPacked, placeAt, sizeOf } from "./packing_state.js";

/**
 * `onMove(i, { x, y })` reports a rectangle over the container, in its units, and
 * `onMove(i)` one next to it. `onKey(i, key)` and `onTurn(i)` are for rectangle i.
 */
export function createBoard({ onMove, onTurn, onKey, isLocked }) {
  const frame = document.createElement("div");
  const svg = add(frame, "svg", { width: "100%", role: "group" });
  const back = add(svg, "g");
  const target = add(svg, "rect", { class: "target", visibility: "hidden" });
  const front = add(svg, "g");
  let instance;
  let places;
  let layout;
  let pieces;
  let drawn; // the width in pixels

  const itemOf = (event) => event.target.closest?.("[data-item]")?.dataset.item;

  /** The upper left corner in pixels. */
  function cornerOf(i, place = places[i]) {
    if (!isPacked(place)) return layout.slots[i];
    const { container, cell } = layout;
    const { height } = sizeOf(instance.rectangles[i], place);
    const top = instance.container.height - place.y - height;
    return { x: container.x + place.x * cell, y: container.y + top * cell };
  }

  function drawContainer() {
    back.replaceChildren();
    const { container, cell } = layout;
    const { x, y, width, height } = container;
    add(back, "rect", { class: "container", x, y, width, height });
    if (cell < 8) return;
    for (let i = 1; i < instance.container.width; i++) {
      const at = x + i * cell;
      const ends = { x1: at, x2: at, y1: y, y2: y + height };
      add(back, "line", { class: "grid", ...ends });
    }
    for (let i = 1; i < instance.container.height; i++) {
      const at = y + i * cell;
      const ends = { x1: x, x2: x + width, y1: at, y2: at };
      add(back, "line", { class: "grid", ...ends });
    }
  }

  function createPiece(i) {
    const attributes = { class: "piece", "data-item": i, tabindex: 0 };
    const group = add(front, "g", { ...attributes, role: "button" });
    add(group, "rect", { class: "bar machine-0" });
    add(group, "text", { class: "inside" }, String(i));
    return group;
  }

  const shift = (piece, { x, y }) =>
    (piece.style.transform = `translate(${x}px, ${y}px)`);

  function render() {
    const width = frame.clientWidth;
    if (!instance || !width) return;
    drawn = width;
    layout = layoutOf(instance, places, width);
    svg.setAttribute("viewBox", `0 0 ${width} ${layout.height}`);
    svg.style.height = `${layout.height}px`;
    drawContainer();
    // Not before asking for the width, or they would fly in from the corner.
    pieces ??= instance.rectangles.map((_, i) => createPiece(i));
    const overlaps = findOverlaps(instance, places);
    pieces.forEach((piece, i) => {
      const place = places[i];
      const { width, height } = sizeOf(instance.rectangles[i], place);
      const size = { width: width * layout.cell, height: height * layout.cell };
      const [rect, text] = piece.children;
      rect.setAttribute("width", size.width);
      rect.setAttribute("height", size.height);
      text.setAttribute("x", size.width / 2);
      text.setAttribute("y", size.height / 2);
      const isSmall = Math.min(size.width, size.height) < 14;
      text.setAttribute("visibility", isSmall ? "hidden" : "visible");
      piece.classList.toggle("packed", isPacked(place));
      piece.classList.toggle("overlaps", overlaps.has(i));
      const where = isPacked(place)
        ? `at (${place.x}, ${place.y})${
            overlaps.has(i) ? ", overlaps another one" : ""
          }`
        : "not packed";
      piece.dataset.tip = `Rectangle ${i}\n${width} × ${height}, ${where}`;
      piece.setAttribute(
        "aria-label",
        `Rectangle ${i}, ${width} by ${height}, ${where}`,
      );
      shift(piece, cornerOf(i));
    });
  }

  const hideTarget = () => target.setAttribute("visibility", "hidden");

  /** Where a rectangle would be put, or `undefined` next to the container. */
  function find(i, { cx, cy }) {
    const { width, height } = sizeOf(instance.rectangles[i], places[i]);
    const { container, cell } = layout;
    const x = (cx - container.x) / cell;
    const y = instance.container.height - (cy - container.y) / cell - height;
    const [middleX, middleY] = [x + width / 2, y + height / 2];
    const { width: columns, height: rows } = instance.container;
    const isOver =
      middleX >= 0 && middleX <= columns && middleY >= 0 && middleY <= rows;
    return isOver ? placeAt(instance, i, places[i], { x, y }) : undefined;
  }

  const isDragging = enableDragging(svg, {
    find: (event) => (isLocked() ? undefined : itemOf(event)),
    origin(i) {
      const { x, y } = cornerOf(i);
      return { cx: x, cy: y };
    },
    move(i, place) {
      if (front.lastChild !== pieces[i]) front.append(pieces[i]);
      pieces[i].classList.add("moving");
      shift(pieces[i], { x: place.cx, y: place.cy });
      const found = find(i, place);
      if (!found) hideTarget();
      else {
        const { width, height } = sizeOf(instance.rectangles[i], found);
        const { x, y } = cornerOf(i, found);
        const { cell } = layout;
        const size = { width: width * cell, height: height * cell };
        for (const [name, value] of Object.entries({ x, y, ...size }))
          target.setAttribute(name, value);
        target.setAttribute("visibility", "visible");
      }
      return found;
    },
    drop(i, found) {
      stopMoving();
      onMove(Number(i), found);
    },
    cancel() {
      stopMoving();
      render();
    },
  });

  function stopMoving() {
    hideTarget();
    for (const piece of pieces) piece.classList.remove("moving");
  }

  svg.addEventListener("click", (event) => {
    const item = itemOf(event);
    if (item !== undefined && !isLocked()) onTurn(Number(item));
  });
  svg.addEventListener("keydown", (event) => {
    const item = itemOf(event);
    if (item === undefined || isLocked() || isDragging()) return;
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (onKey(Number(item), event.key)) event.preventDefault();
  });
  explain(svg);
  new ResizeObserver(() => {
    if (frame.clientWidth !== drawn) render(); // and not for another height
  }).observe(frame);

  return {
    element: frame,
    show(newInstance, newPlaces) {
      const isSame =
        JSON.stringify(newInstance.rectangles) ===
        JSON.stringify(instance?.rectangles);
      [instance, places] = [newInstance, newPlaces];
      if (!isSame) {
        front.replaceChildren();
        pieces = undefined;
      }
      render();
    },
  };
}
