// Connects the page, the stage, and CP-SAT. Created in December 2026.
//
// A problem has `create(random)` for a bad first state, `pieces(state)` to draw,
// `items(state)` as `{ id, at }` that a click can free, `cost(state)` to be
// minimized, `numbers(state)`, `data(state, free)` for its `.solve.js`, and
// `apply(state, answer)`. Some have their own `pick(state, point, size)`.
import { CodeRunner } from "../../dist/site/widgets/cpsat/client.js";
import { nearest, randomNumbers } from "./geometry.js";
import { createStage } from "./stage.js";
import roster from "./roster.js";
import districts from "./districts.js";
import triangles from "./triangles.js";
import knapsack from "./knapsack.js";
import vehicles from "./vehicles.js";
import budget from "./budget.js";

const PROBLEMS = { roster, districts, triangles, knapsack, vehicles, budget };
const find = (selector) => document.querySelector(selector);
const svg = find("svg");
const slider = find("input");
const stage = createStage(svg);
const runner = new CodeRunner();

let problem;
let code;
let state;
let first; // cost at the start
let moves;
let seed = 5;
let run = 0; // changes when another problem begins
let isBusy = false;
let isAutomatic = false;
let waiting; // what was clicked during a move
let failed = new Set(); // centers without an improvement
// Loads the solver before the first click.
const WARM_UP = `import { CpModel, CpSolver } from "cpsat";
  const model = new CpModel(); model.newBoolVar("x");
  await new CpSolver().solve(model);`;
let ready = runner.run(WARM_UP, () => {}).catch(() => {});
let start; // where the reader began to draw a box

async function open(name) {
  problem = PROBLEMS[name];
  location.hash = name;
  for (const button of document.querySelectorAll("nav button"))
    button.setAttribute("aria-current", button.name === name);
  find(".text").textContent = problem.text;
  for (const [key, value] of Object.entries(problem.size)) slider[key] = value;
  code = await (await fetch(`${name}.solve.js`)).text();
  restart();
}

function restart() {
  if (isBusy) runner.stop();
  [run, isBusy, waiting, moves] = [run + 1, false, undefined, 0];
  setAutomatic(false);
  state = problem.create(randomNumbers(seed));
  first = problem.cost(state);
  failed = new Set();
  stage.reset(problem, state);
  find(".status").textContent = "";
  svg.classList.remove("solving");
  showNumbers();
}

function setAutomatic(value) {
  isAutomatic = value;
  find("button[name=auto]").textContent = value ? "Pause" : "Run automatically";
}

function showNumbers() {
  const better = Math.round(100 * (1 - problem.cost(state) / first));
  const all = { ...problem.numbers(state), Moves: moves };
  if (first > 0) all["Better than at the start"] = `${better} %`;
  find("dl").replaceChildren(
    ...Object.entries(all).map(([name, value]) => {
      const box = document.createElement("div");
      const [dt, dd] = ["dt", "dd"].map((tag) => document.createElement(tag));
      [dt.textContent, dd.textContent] = [name, value];
      box.append(dt, dd);
      return box;
    }),
  );
  find("output").textContent = slider.value;
}

function pick(point) {
  const size = slider.valueAsNumber;
  return problem.pick
    ? problem.pick(state, point, size)
    : nearest(problem.items(state), point, size);
}

/** What is in a box, but not more than CP-SAT can solve in a moment. */
function pickBox([x1, y1, x2, y2]) {
  const inside = problem
    .items(state)
    .filter(({ at: [x, y] }) => x >= x1 && x <= x2 && y >= y1 && y <= y2);
  const middle = [(x1 + x2) / 2, (y1 + y2) / 2];
  return nearest(inside, middle, problem.most ?? slider.max);
}

async function improve(ids, point) {
  if (!ids.length) return;
  if (isBusy) {
    waiting = [ids, point];
    return;
  }
  const own = run;
  isBusy = true;
  const free = problem.allow?.(state, ids) ?? ids;
  stage.mark([]);
  stage.destroy(free, point);
  svg.classList.add("solving");
  const lines = [];
  let status = "";
  let saved = 0;
  try {
    const data = Object.entries(problem.data(state, free))
      .map(([key, value]) => `const ${key} = ${JSON.stringify(value)};`)
      .join(" ");
    await ready;
    if (own !== run) return;
    const solved = await runner.run(`${data}\n${code}`, (l) => lines.push(l));
    if (own !== run) return;
    const next = problem.apply(state, JSON.parse(lines.pop()), free);
    saved = problem.cost(state) - problem.cost(next);
    state = next;
    moves++;
    const time = `CP-SAT needed ${Math.round(1000 * solved.wallTime)} ms.`;
    const proof = solved.status === "OPTIMAL" ? "" : " It ran out of time.";
    status = saved > 0 ? `Better! ${time}${proof}` : `Already the best here.`;
    if (saved <= 0 && proof) status = `Nothing better found.${proof}`;
  } catch (error) {
    if (own !== run) return;
    console.error(error);
    status = `The move did not work: ${error.message}`;
  }
  isBusy = false;
  svg.classList.remove("solving");
  find(".status").textContent = status;
  showNumbers();
  const done = stage.build(problem, state);
  if (waiting) {
    const next = waiting;
    waiting = undefined;
    await done;
    if (own === run) improve(...next);
  }
  await done;
  return saved;
}

async function runAutomatically() {
  setAutomatic(true);
  const own = run;
  while (isAutomatic && own === run) {
    const centers = (problem.centers ?? problem.items)(state)
      .map(({ at }) => at)
      .filter((at) => !failed.has(String(at)));
    if (!centers.length) {
      find(".status").textContent =
        "No click of this size improves it anymore: a local optimum.";
      break;
    }
    const point = centers[Math.floor(Math.random() * centers.length)];
    const saved = await improve(pick(point), point);
    if (saved > 0) failed.clear();
    else failed.add(String(point));
  }
  if (own === run) setAutomatic(false);
}

const boxTo = ([x, y]) => [
  Math.min(x, start[0]),
  Math.min(y, start[1]),
  Math.max(x, start[0]),
  Math.max(y, start[1]),
];
const isBox = ([x1, y1, x2, y2]) => Math.max(x2 - x1, y2 - y1) > 12;

svg.addEventListener("pointerdown", (event) => {
  if (event.button) return;
  start = stage.locate(event);
  svg.setPointerCapture(event.pointerId);
});
svg.addEventListener("pointermove", (event) => {
  if (isAutomatic) return;
  const point = stage.locate(event);
  const box = start && boxTo(point);
  if (box && isBox(box)) {
    stage.outline(box);
    stage.mark(pickBox(box));
  } else stage.mark(pick(point));
});
svg.addEventListener("pointerup", (event) => {
  if (!start) return;
  const point = stage.locate(event);
  const box = boxTo(point);
  start = undefined;
  stage.outline();
  setAutomatic(false);
  if (isBox(box)) {
    const [x1, y1, x2, y2] = box;
    improve(pickBox(box), [(x1 + x2) / 2, (y1 + y2) / 2]);
  } else improve(pick(point), point);
});
svg.addEventListener("pointercancel", () => {
  start = undefined;
  stage.outline();
});
svg.addEventListener("pointerleave", () => {
  if (!start) stage.mark([]);
});
slider.addEventListener("input", () => {
  failed.clear();
  showNumbers();
});
find("button[name=auto]").addEventListener("click", () =>
  isAutomatic ? setAutomatic(false) : runAutomatically(),
);
find("button[name=restart]").addEventListener("click", restart);
find("button[name=random]").addEventListener("click", () => {
  seed = Math.floor(Math.random() * 1e6);
  restart();
});
for (const [name, { title }] of Object.entries(PROBLEMS)) {
  const button = document.createElement("button");
  [button.name, button.textContent] = [name, title];
  button.addEventListener("click", () => open(name));
  find("nav").append(button);
}
const wanted = location.hash.slice(1);
await open(wanted in PROBLEMS ? wanted : "roster");
