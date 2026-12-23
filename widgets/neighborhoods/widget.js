// Problems that get better with every click, created in December 2026.
//
// `<!-- widget: neighborhoods/roster -->` shows one problem, without a name the
// reader can switch between those in `GALLERY`. `search.js` knows the solution and
// explains what a problem is, `stage.js` draws it, and `code/` has what CP-SAT
// runs for a move; this file connects them. To add a problem, write
// `problems/<name>.js` and `code/<name>.js` and add its name below.
import { CodeRunner } from "../cpsat/client.js";
import { createEditor } from "../cpsat/editor.js";
import { duration, element } from "../cpsat/html.js";
import { loadStyle } from "../cpsat/style.js";
import { towards } from "./geometry.js";
import budget from "./problems/budget.js";
import districts from "./problems/districts.js";
import knapsack from "./problems/knapsack.js";
import roster from "./problems/roster.js";
import triangles from "./problems/triangles.js";
import vehicles from "./problems/vehicles.js";
import { Search } from "./search.js";
import { createStage } from "./stage.js";
import { describe, VIEW } from "./view.js";

const PROBLEMS = { roster, districts, vehicles, budget, triangles, knapsack };
const GALLERY = ["roster", "districts", "vehicles", "budget", "triangles"];
const SEED = 5; // everybody starts with the same problems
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
  const only = root.dataset.argument;
  const names = only ? [only] : GALLERY;
  const [editor, , ...originals] = await Promise.all([
    createEditor("Code of a move", () => (codes[current] = editor.code)),
    loadStyle(new URL("widget.css", import.meta.url)),
    ...names.map(load),
  ]);
  const original = Object.fromEntries(names.map((n, i) => [n, originals[i]]));
  const codes = { ...original }; // with the changes of the reader
  const view = element("div", "neighborhoods", VIEW);
  const find = (selector) => view.querySelector(selector);
  const button = (name) => find(`button[name=${name}]`);
  const [svg, slider] = [find("svg"), find("input")];
  const [status, output] = [find(".nb-status"), find(".nb-output")];
  find(".nb-given").after(editor.element);
  root.append(view);

  const stage = createStage(svg);
  const runner = new CodeRunner();
  let current; // name of the problem
  let search;
  let seed = SEED;
  let isBusy = false;
  let isAutomatic = false;
  let warm; // whether the solver is ready, as a promise
  let isLoaded = false;
  let pointed; // where the next move would be
  let hasKeyboard = false;
  let corner; // where the reader began to draw a box
  let waiting; // what the reader chose during a move

  function open(name) {
    current = name;
    const { title, text, size } = PROBLEMS[name];
    for (const tab of view.querySelectorAll("nav button"))
      tab.setAttribute("aria-current", tab.name === name);
    find(".nb-title").textContent = only
      ? `${title}: improve it with your clicks`
      : "More problems to improve with your clicks";
    find(".nb-text").textContent = text;
    svg.setAttribute(
      "aria-label",
      `${title}. Arrow keys choose a place, space improves the solution there.`,
    );
    for (const key of ["min", "max", "value"]) slider[key] = size[key];
    editor.code = codes[name];
    output.hidden = true;
    restart();
    const given = Object.keys(search.problem.data(search.state, []));
    find(".nb-given").innerHTML = `It gets ${given
      .map((n) => `<code>${n}</code>`)
      .join(", ")} as constants.
      Your next move uses your changes. Lines that it prints before the answer
      appear below.`;
  }

  function restart() {
    stop();
    const problem = PROBLEMS[current];
    search = new Search(problem, seed, slider.valueAsNumber);
    stage.reset(problem, search.state);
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

  function setAutomatic(value) {
    isAutomatic = value;
    button("auto").textContent = value ? "Pause" : "Run automatically";
    // Nobody wants to hear about several moves a second.
    status.setAttribute("aria-live", value ? "off" : "polite");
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
    isBusy = true;
    if (!isLoaded) status.textContent = "Loading the solver…";
    // Without a click, only show moves that change something.
    const isShown = !isAutomatic;
    stage.mark(isShown ? [] : free);
    if (isShown) stage.destroy(free, place);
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
      if (!isShown && result.isChanged) stage.destroy(free, place);
      await stage.build(own.problem, own.state);
      return true;
    } catch (error) {
      if (own === search) {
        isBusy = false;
        svg.classList.remove("solving");
        status.textContent = `The move did not work: ${error.message}`;
        stage.build(own.problem, own.state);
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
    else if (!isAutomatic && !corner) point(pointed);
  }

  /** What a reader asks for. While a move is calculated, the last one waits. */
  function choose(...choice) {
    setAutomatic(false);
    if (isBusy) waiting = choice;
    else improve(...choice);
  }
  const chooseAt = (place) => choose(() => search.pick(place), place);

  async function runAutomatically() {
    setAutomatic(true);
    point(undefined);
    const own = search;
    while (isAutomatic && own === search && !search.isStuck) {
      if (isBusy) {
        await pause(PAUSE);
        continue;
      }
      const place = search.suggest();
      if (!(await improve(() => search.pick(place), place))) break;
    }
    if (own === search && isAutomatic) setAutomatic(false);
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
    if (isAutomatic && !corner) return;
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
      if (!isAutomatic && !corner) point(undefined);
    });
  svg.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.altKey || event.metaKey) return;
    const { width, height } = search.problem;
    const from = pointed ?? [width / 2, height / 2];
    if (event.key.startsWith("Arrow")) {
      setAutomatic(false);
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
    if (isAutomatic) setAutomatic(false);
    else if (search.isStuck)
      status.textContent = describe({ saved: 0 }, "", search);
    else runAutomatically();
  });
  button("restart").addEventListener("click", restart);
  button("random").addEventListener("click", () => {
    seed = Math.floor(Math.random() * 1e9);
    restart();
  });
  button("reset").addEventListener("click", () => {
    editor.code = codes[current] = original[current];
  });
  slider.addEventListener("input", () => {
    search.resize(slider.valueAsNumber);
    showNumbers();
  });
  for (const name of names) {
    const tab = element("button", "");
    [tab.type, tab.name] = ["button", name];
    tab.textContent = PROBLEMS[name].title;
    tab.addEventListener("click", () => {
      if (name !== current) open(name);
    });
    find("nav").append(tab);
  }
  find("nav").hidden = Boolean(only);
  open(names[0]);
}
