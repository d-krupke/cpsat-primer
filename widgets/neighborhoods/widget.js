// Problems that get better with every click, created in December 2026.
//
// `<!-- widget: neighborhoods/roster -->` shows the problem `roster`; the chapter
// introduces it. `search.js` knows the solution and explains what a problem is,
// `stage.js` draws it, and `code/` has what CP-SAT runs for a move; this file
// connects them. To add a problem, write `problems/<name>.js` and `code/<name>.js`,
// add its name below, and put its marker into a chapter with `book.toml`.
import { CodeRunner } from "../cpsat/client.js";
import { createEditor } from "../cpsat/editor.js";
import { duration, element } from "../cpsat/html.js";
import { loadStyle } from "../cpsat/style.js";
import { createSwitch } from "../cpsat/switch.js";
import { createFieldIn } from "../instances/field.js";
import { randomNumbers, towards } from "./geometry.js";
import budget from "./problems/budget.js";
import districts from "./problems/districts.js";
import knapsack from "./problems/knapsack.js";
import roster from "./problems/roster.js";
import triangles from "./problems/triangles.js";
import vehicles from "./problems/vehicles.js";
import { Search } from "./search.js";
import { createStage } from "./stage.js";
import { describe, viewOf } from "./view.js";

const PROBLEMS = { roster, districts, vehicles, budget, triangles, knapsack };
const SEED = 5; // everybody starts with the same problem
const PAUSE = 160; // milliseconds to see what the next automatic move changes
const BOX = 12; // a shorter way of the pointer is a click
const WARM_UP = `import { CpModel, CpSolver } from "cpsat";
  const model = new CpModel();
  model.newBoolVar("x");
  await new CpSolver().solve(model);`;

const pause = (time) => new Promise((resolve) => setTimeout(resolve, time));

async function load(name) {
  const response = await fetch(new URL(`code/${name}.js`, import.meta.url));
  if (!response.ok) throw new Error(`code/${name}.js is missing`);
  return (await response.text()).trimEnd();
}

export async function mount(root) {
  const name = root.dataset.argument;
  const problem = PROBLEMS[name];
  const [original, editor] = await Promise.all([
    load(name),
    createEditor("Code of a move", () => search.retry()),
    loadStyle(new URL("widget.css", import.meta.url)),
  ]);
  const view = element("div", "neighborhoods", viewOf(problem));
  const find = (selector) => view.querySelector(selector);
  const button = (name) => find(`button[name=${name}]`);
  const [svg, slider] = [find("svg"), find("input")];
  const [status, output] = [find(".nb-status"), find(".nb-output")];
  find(".nb-given").after(editor.element);
  root.append(view);

  const stage = createStage(svg);
  const runner = new CodeRunner();
  const automatic = createSwitch(button("auto"));
  let search;
  let first; // the state that a reader starts with
  let isBusy = false;
  let warm; // whether the solver is ready, as a promise
  let isLoaded = false;
  let pointed; // where the next move would be
  let hasKeyboard = false;
  let corner; // where the reader began to draw a box
  let waiting; // what the reader chose during a move

  function showRandomProblem(seed) {
    first = problem.create(randomNumbers(seed));
    field.show(problem.format(first));
    restart();
  }

  function useInstance({ instance, notes }, source) {
    first = problem.start(instance, randomNumbers(SEED));
    restart();
    const opened = source ? [`Opened ${source}.`] : [];
    status.textContent = [...opened, ...notes].join(" ");
  }

  function restart() {
    stop();
    search = new Search(problem, first, slider.valueAsNumber);
    stage.reset(problem, search.state, search.view);
    point(undefined);
    status.textContent = "";
    showNumbers();
  }

  /** Nothing of a stopped move may arrive later. */
  function stop() {
    setAutomatic(false);
    waiting = undefined;
    if (isBusy) {
      runner.stop();
      [warm, isLoaded] = [undefined, false];
    }
    isBusy = false;
    svg.classList.remove("solving");
  }

  function warmUp() {
    // If this fails, the move itself will tell why.
    warm ??= runner.run(WARM_UP, () => {}).catch(() => {});
    return warm;
  }

  /** `isInterrupted` if it ends because of something else the reader does. */
  function setAutomatic(value, isInterrupted = false) {
    // Nobody wants to hear about several moves a second.
    status.setAttribute("aria-live", value ? "off" : "polite");
    return automatic.turn(value, { isInterrupted });
  }

  function showNumbers() {
    find("dl").replaceChildren(
      ...Object.entries(search.numbers).map(([name, value]) => {
        const box = element("div", "", "<dt></dt><dd></dd>");
        [box.firstChild.textContent, box.lastChild.textContent] = [name, value];
        return box;
      }),
    );
    find("output").textContent = search.size;
  }

  function point(place) {
    pointed = place;
    stage.mark(place ? search.pick(place) : []);
    stage.aim(hasKeyboard ? place : undefined);
  }

  /** One move; `pick` tells what is free. Returns whether it worked. */
  async function improve(pick, place) {
    const own = search;
    const free = pick();
    if (!free.length) return false;
    const remaining = problem.remains?.(own.state, free);
    isBusy = true;
    if (!isLoaded) status.textContent = "Loading the solver…";
    // Without a click, only show moves that change something.
    const isShown = !automatic.isOn;
    stage.mark(isShown ? [] : free);
    if (isShown) stage.destroy(free, place, remaining);
    svg.classList.add("solving");
    try {
      await warmUp();
      if (own !== search) return false;
      const result = await own.improve(runner, free, place, editor.code);
      if (own !== search) return false;
      isLoaded = true;
      output.textContent = result.printed.join("\n");
      output.hidden = !output.textContent;
      status.textContent = describe(result, duration(result.seconds), own);
      showNumbers();
      isBusy = false; // the next click need not wait for the animation
      svg.classList.remove("solving");
      stage.mark([]);
      if (!isShown && result.isChanged) stage.destroy(free, place, remaining);
      await stage.build(problem, own.state);
      return true;
    } catch (error) {
      if (own === search) {
        isBusy = false;
        svg.classList.remove("solving");
        status.textContent = `The move did not work: ${error.message}`;
        stage.mark([]);
        stage.build(problem, own.state);
      }
      return false;
    } finally {
      if (own === search && !isBusy) next();
    }
  }

  function next() {
    const choice = waiting;
    waiting = undefined;
    if (choice) improve(...choice);
    else if (!automatic.isOn && !corner) point(pointed);
  }

  /** What a reader asks for. While a move is calculated, the last one waits. */
  function choose(...choice) {
    setAutomatic(false, true);
    if (isBusy) waiting = choice;
    else improve(...choice);
  }
  const chooseAt = (place) => choose(() => search.pick(place), place);

  async function runAutomatically() {
    const goesOn = setAutomatic(true);
    point(undefined);
    const own = search;
    while (goesOn() && own === search && !search.isStuck) {
      if (isBusy) {
        await pause(PAUSE);
        continue;
      }
      const place = search.suggest();
      if (!(await improve(() => search.pick(place), place))) break;
    }
    if (own === search && goesOn()) setAutomatic(false);
  }

  const boxTo = ([x, y]) => [
    Math.min(x, corner[0]),
    Math.min(y, corner[1]),
    Math.max(x, corner[0]),
    Math.max(y, corner[1]),
  ];
  const isBox = ([x1, y1, x2, y2]) => Math.max(x2 - x1, y2 - y1) > BOX;
  function endBox() {
    corner = undefined;
    stage.outline();
  }

  for (const type of ["pointermove", "pointerdown", "focus"])
    svg.addEventListener(type, warmUp, { once: true });
  svg.addEventListener("pointerdown", (event) => {
    if (event.button) return;
    hasKeyboard = false;
    corner = stage.locate(event);
    svg.setPointerCapture(event.pointerId);
  });
  svg.addEventListener("pointermove", (event) => {
    if (automatic.isOn && !corner) return;
    const place = stage.locate(event);
    const box = corner && boxTo(place);
    if (box && isBox(box)) {
      stage.outline(box);
      stage.mark(search.pickBox(box));
    } else if (event.pointerType !== "touch") {
      hasKeyboard = false;
      stage.outline();
      point(place);
    }
  });
  svg.addEventListener("pointerup", (event) => {
    if (!corner) return;
    const place = stage.locate(event);
    const box = boxTo(place);
    endBox();
    if (isBox(box)) {
      const middle = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2];
      choose(() => search.pickBox(box), middle);
    } else chooseAt(place);
  });
  svg.addEventListener("pointercancel", () => {
    endBox();
    point(undefined);
  });
  for (const type of ["pointerleave", "blur"])
    svg.addEventListener(type, () => {
      if (!automatic.isOn && !corner) point(undefined);
    });
  svg.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.altKey || event.metaKey) return;
    const from = pointed ?? search.view.map((length) => length / 2);
    if (event.key.startsWith("Arrow")) {
      setAutomatic(false, true);
      hasKeyboard = true;
      point(towards(search.centers, from, event.key));
    } else if (event.key === " " || event.key === "Enter") {
      hasKeyboard = true;
      pointed = from;
      chooseAt(from);
    } else return;
    event.preventDefault(); // scrolling
  });

  button("auto").addEventListener("click", () => {
    if (automatic.isOn) setAutomatic(false);
    else if (search.isStuck)
      status.textContent = describe({ saved: 0 }, "", search);
    else runAutomatically();
  });
  button("restart").addEventListener("click", restart);
  button("random").addEventListener("click", () =>
    showRandomProblem(Math.floor(Math.random() * 1e9)),
  );
  button("reset").addEventListener("click", () => {
    editor.code = original;
    search.retry();
  });
  slider.addEventListener("input", () => {
    search.resize(slider.valueAsNumber);
    showNumbers();
  });

  find(".nb-text").textContent = problem.text;
  find(".nb-task span").textContent = problem.task;
  svg.setAttribute(
    "aria-label",
    `${problem.title}. Arrow keys choose a place, space improves the solution there.`,
  );
  for (const key of ["min", "max", "value"]) slider[key] = problem.size[key];
  editor.code = original;
  const field = createFieldIn(view, {
    read: problem.read,
    use: useInstance,
    otherwise: "Until this is fixed, the picture keeps the previous problem.",
  });
  showRandomProblem(SEED);
  const given = Object.keys(problem.data(search.state, []));
  find(".nb-given").innerHTML = `It gets ${given
    .map((n) => `<code>${n}</code>`)
    .join(", ")} as constants.
    Your next move uses your changes. Lines that it prints before the answer
    appear below.`;
}
