// Moving a dot of the chart with mouse, pen, or finger, created in December 2026.
// A short movement remains a click. Fingers have to rest on the dot for a
// moment first, because otherwise nobody could scroll past the chart.
const CLICK = 4; // pixels a mouse may move during a click
const HOLD = 250; // milliseconds

/**
 * `find(event)` gives the item below the pointer, `origin(item)` its place as
 * { cx, cy }, and `move(item, place)` shows it elsewhere and returns whatever
 * `drop(item, result)` needs. `cancel()` has to show the original again.
 * Returns whether an item is being moved.
 */
export function enableDragging(svg, { find, origin, move, drop, cancel }) {
  let grip; // the item below the pressed pointer
  let suppressClick = false;

  function start() {
    grip.dragging = true;
    svg.classList.add("dragging");
    svg.setPointerCapture(grip.pointer);
    grip.result = move(grip.item, grip.from);
  }

  /** Forget the pressed pointer and return what it did. */
  function release() {
    const released = grip;
    clearTimeout(released?.timer);
    grip = undefined;
    svg.classList.remove("dragging");
    return released;
  }

  svg.addEventListener("pointerdown", (event) => {
    if (grip) {
      // A second finger means zooming.
      if (release().dragging) cancel();
      return;
    }
    suppressClick = false;
    const item = event.button === 0 ? find(event) : undefined;
    if (item === undefined) return;
    const { cx, cy } = origin(item);
    grip = {
      item,
      pointer: event.pointerId,
      touch: event.pointerType === "touch",
      from: { cx, cy },
      x: event.clientX,
      y: event.clientY,
    };
    if (grip.touch) grip.timer = setTimeout(start, HOLD);
  });

  svg.addEventListener("pointermove", (event) => {
    if (event.pointerId !== grip?.pointer) return;
    const [dx, dy] = [event.clientX - grip.x, event.clientY - grip.y];
    const far = Math.hypot(dx, dy) > CLICK;
    if (!grip.dragging) {
      if (!far) return;
      if (grip.touch) return void release(); // scrolls
      start();
    }
    if (far) grip.moved = true;
    const { cx, cy } = grip.from;
    if (grip.moved) grip.result = move(grip.item, { cx: cx + dx, cy: cy + dy });
  });

  svg.addEventListener("pointerup", (event) => {
    if (event.pointerId !== grip?.pointer) return;
    const { dragging, moved, item, result } = release();
    if (!dragging || !moved) return; // a click follows
    suppressClick = true;
    drop(item, result);
  });
  svg.addEventListener("pointercancel", () => {
    if (release()?.dragging) cancel();
  });
  svg.addEventListener(
    "click",
    (event) => {
      if (suppressClick) event.stopImmediatePropagation();
      suppressClick = false;
    },
    { capture: true },
  );
  // Without these, the page would scroll or open a menu during the movement.
  svg.addEventListener(
    "touchmove",
    (event) => {
      if (grip?.dragging) event.preventDefault();
    },
    { passive: false },
  );
  svg.addEventListener("contextmenu", (event) => {
    if (grip?.touch) event.preventDefault();
  });

  return () => Boolean(grip?.dragging);
}
