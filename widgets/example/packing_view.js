// The packing example as a playground, created in December 2026: readers pack
// rectangles by hand and compare that with CP-SAT. The code stays the only place
// for the rectangles and the container, so every change of them is written there.
import { appendLog, element } from "../cpsat/html.js";
import { createBoard } from "./packing_board.js";
import { readPacking, writePacking } from "./packing_code.js";
import { PRESETS, randomRectangles } from "./packing_instances.js";
import * as state from "./packing_state.js";

const { MAX_RECTANGLES, MAX_SIDE } = state;
const side = (name, label) => `<input type="number" name="${name}" required
  min="1" max="${MAX_SIDE}" step="1" aria-label="${label} of the container">`;
const CONTROLS = `
  <fieldset class="packing-row" aria-label="Problem">
    <select name="preset" aria-label="Example">
      <option value="" disabled>Your own rectangles</option>
      ${Object.entries(PRESETS)
        .map(([key, [title]]) => `<option value="${key}">${title}</option>`)
        .join("")}
    </select>
    <button type="button" name="random">New random rectangles</button>
    <span>Container ${side("width", "Width")} × ${side(
      "height",
      "Height",
    )}</span>
    <label><input type="checkbox" name="rotate"> Allow rotations</label>
  </fieldset>
  <p class="packing-help"></p>`;
const RESULT = `
  <p class="packing-status" role="status"></p>
  <div class="packing-row">
    <button type="button" class="packing-solve">Solve with CP-SAT</button>
    <button type="button" name="swap">Back to my packing</button>
    <button type="button" name="empty">Take all out</button>
  </div>
  <pre class="packing-log" tabindex="0" aria-label="Log of CP-SAT" hidden></pre>`;
const HELP = "Drag rectangles into the container.";
const PAUSED = `This only shows CP-SAT's packing now. To pack by hand, the code
  needs plain whole numbers for at most ${MAX_RECTANGLES} rectangles.`;
const ARROWS = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, 1],
  ArrowDown: [0, -1],
};

export const packingCaption = ({ packings: [{ boxes }] }) =>
  count(
    boxes.map(() => ({ value: 1 })),
    boxes.map(({ isPacked }) => (isPacked ? { x: 0 } : {})),
  );

function count(rectangles, places) {
  const packed = state.packedCount(places);
  const text = `${packed} of ${rectangles.length} rectangles are packed`;
  if (rectangles.every(({ value }) => value === 1)) return `${text}.`;
  return `${text}, with a value of ${state.packedValue(
    { rectangles },
    places,
  )}.`;
}

/** Used like `createChartView`, with the same parameters and functions. */
export function createPackingView(root, chart, original, cell) {
  const form = element("form", "example-chart packing", CONTROLS);
  form.addEventListener("submit", (event) => event.preventDefault());
  const { preset, random, width, height, rotate } = form.elements;
  const fieldset = form.querySelector("fieldset");
  let instance;
  let places;
  let own; // the last packing by hand
  let answer; // CP-SAT's packing of the same rectangles
  let isSolved = false; // whether `places` are CP-SAT's
  let isPaused = false; // the code is written in another way
  let isBusy = false;
  let isWriting = false;
  let note = "";

  const board = createBoard({
    onMove: (i, place) => put(i, place ?? { isRotated: false }),
    onTurn: turn,
    onKey: press,
    isLocked: () => isBusy || isPaused,
  });
  form.append(board.element);
  form.insertAdjacentHTML("beforeend", RESULT);
  const { swap, empty } = form.elements;
  const solve = form.querySelector(".packing-solve");
  const status = form.querySelector(".packing-status");
  const log = form.querySelector(".packing-log");
  root.append(form);

  function render() {
    board.show(instance, places);
    const key = Object.keys(PRESETS).find((key) => {
      const { rectangles, container } = PRESETS[key][1];
      const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
      return (
        same(rectangles, instance.rectangles) &&
        same(container, instance.container)
      );
    });
    preset.value = key ?? "";
    width.value = instance.container.width;
    height.value = instance.container.height;
    rotate.checked = instance.mayRotate;
    fieldset.disabled = isBusy || isPaused;
    form.classList.toggle("busy", isBusy);
    solve.textContent = isBusy ? "Stop" : "Solve with CP-SAT";
    swap.textContent =
      isSolved || !answer ? "Back to my packing" : "Show CP-SAT's packing";
    swap.disabled = isBusy || isPaused || !(isSolved ? own : answer);
    empty.disabled = isBusy || isPaused || !state.packedCount(places);
    const turning = instance.mayRotate ? " Click one to rotate it." : "";
    form.querySelector(".packing-help").textContent = isPaused
      ? PAUSED
      : HELP + turning;
    say();
  }

  function say() {
    const parts = [count(instance.rectangles, places)];
    const overlaps = [...state.findOverlaps(instance, places)];
    if (overlaps.length) parts.push(`Some overlap: ${overlaps.join(", ")}.`);
    else if (answer && !isSolved) {
      const value = state.packedValue(instance, answer);
      const missing = value - state.packedValue(instance, places);
      if (missing > 0) parts.push("CP-SAT has found a better packing.");
      else parts.push("CP-SAT has not found a better one.");
    }
    status.textContent = [...parts, note].filter(Boolean).join(" ");
  }

  /** A packing by hand. */
  function showOwn(newPlaces) {
    [places, own, isSolved, note] = [newPlaces, newPlaces, false, ""];
    render();
  }

  function put(i, place) {
    showOwn(places.with(i, place));
  }

  function tell(text) {
    note = text;
    say();
  }

  function turn(i) {
    if (!instance.mayRotate) return tell("Rotations are not allowed.");
    const turned = state.turn(instance, i, places[i]);
    if (turned) put(i, turned);
    else tell(`Rotated, rectangle ${i} does not fit into the container.`);
  }

  /** Returns whether the key means something. */
  function press(i, key) {
    if (key === " " || key === "Enter") turn(i);
    else if (key === "Delete" || key === "Backspace")
      put(i, { isRotated: false });
    else if (ARROWS[key]) {
      const { x, y } = places[i];
      const [dx, dy] = ARROWS[key];
      const place = state.isPacked(places[i])
        ? state.placeAt(instance, i, places[i], { x: x + dx, y: y + dy })
        : state.findFree(instance, places, i);
      if (place) put(i, place);
      else tell(`There is no free place for rectangle ${i}.`);
    } else return false;
    return true;
  }

  /** Another problem makes all packings but the given one meaningless. */
  function adopt(newInstance, newPlaces, { isOwn = false } = {}) {
    [instance, places] = [newInstance, newPlaces];
    own = isOwn && state.packedCount(places) ? places : undefined;
    [answer, isSolved, isPaused, note] = [undefined, false, false, ""];
    log.hidden = true; // it was about something else
    render();
  }

  function change(changed, newPlaces) {
    isWriting = true;
    cell.code = writePacking(cell.code, changed);
    isWriting = false;
    if (newPlaces) adopt(changed, newPlaces, { isOwn: true });
    else adopt(changed, state.emptyPlaces(changed));
  }

  function showAnswer(newPlaces, newNote) {
    [places, answer, isSolved, note] = [newPlaces, newPlaces, true, newNote];
    render();
  }

  /** What CP-SAT has packed, whatever the code looks like. */
  function showOnly({ packings: [packing] }) {
    const { width, height, boxes } = packing;
    const rectangles = boxes.map((box) => ({ ...box, value: 1 }));
    const container = { width, height };
    instance = { rectangles, container, mayRotate: true };
    places = state.placesOf(instance, boxes);
    [own, answer, isSolved, isPaused] = [undefined, undefined, true, true];
    render();
  }

  preset.addEventListener("change", () => change(PRESETS[preset.value][1]));
  random.addEventListener("click", () => {
    const rectangles = randomRectangles(instance.container);
    change({ ...instance, rectangles });
  });
  for (const field of [width, height]) {
    const apply = () => {
      const number = field.valueAsNumber;
      if (number === instance.container[field.name]) return;
      if (!field.reportValidity()) return;
      const container = { ...instance.container, [field.name]: number };
      const changed = { ...instance, container };
      change(changed, state.keepAllowed(changed, places));
    };
    field.addEventListener("change", apply);
    field.addEventListener("keydown", (event) => {
      if (event.key === "Enter") apply();
    });
  }
  rotate.addEventListener("change", () => {
    const changed = { ...instance, mayRotate: rotate.checked };
    change(changed, state.keepAllowed(changed, places));
  });
  solve.addEventListener("click", () => cell.toggle());
  swap.addEventListener("click", () => {
    if (isSolved) showOwn(own);
    else showAnswer(answer, "This is CP-SAT's packing.");
  });
  empty.addEventListener("click", () => showOwn(state.emptyPlaces(instance)));

  function refresh(isOriginal) {
    if (isWriting) return;
    const found = readPacking(cell.code);
    if (!found || found.rectangles.length > MAX_RECTANGLES) {
      [isPaused, answer] = [true, undefined];
      note = "Run the changed code to update the chart.";
      return render();
    }
    if (isOriginal) {
      adopt(found, state.emptyPlaces(found));
      showAnswer(state.placesOf(found, original.packings[0].boxes), "");
    } else if (JSON.stringify(found) !== JSON.stringify(instance))
      adopt(found, state.emptyPlaces(found));
    else adopt(found, places, { isOwn: !isSolved });
  }
  refresh(true);

  return {
    refresh,
    show(structure) {
      const boxes = structure?.packings[0]?.boxes;
      if (!boxes) return tell("The code did not find a packing to show.");
      const found = isPaused ? undefined : state.placesOf(instance, boxes);
      if (found) showAnswer(found, "This is CP-SAT's packing.");
      else showOnly(structure);
    },
    /** What the cell says about running the code. */
    report: tell,
    print: (line) => appendLog(log, `${line}\n`),
    set busy(value) {
      isBusy = value;
      if (isBusy) {
        log.textContent = "";
        log.hidden = false;
      }
      render();
    },
  };
}
