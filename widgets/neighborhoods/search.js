// The search behind the picture, created in December 2026: the current solution of
// a problem, which moves are left to try, and how to make one with CP-SAT.
//
// A problem in `problems/` has
// - `title`, `text`, a `task` for the reader, `width`, `height`, and the `size` of a move for the slider
// - `create(random)`: a bad first state of a random instance, `pieces(state)`: what
//   `stage.js` draws, and optional `view(state)`: other `[width, height]`
// - for the data of the reader: `hint` what to write, `format(state)` as text,
//   `read(text)` as `{ instance, notes }`, and `start(instance, random)`: a bad state
// - `items(state)`: what a move can free, as `{ id, at }`; a click takes the
//   nearest ones unless there is an own `pick(state, point, size)`
// - `cost(state)`: to be minimized (below zero if it is something to collect),
//   `numbers(state)`: to be shown
// - `data(state, free)`: the constants for its code in `code/`, `answer`: what this
//   code has to print, `isValid(state, answer, free)`, `apply(state, answer, free)`
// - optional `allow(state, ids)`: which of them may be free together, `centers()`:
//   where to try moves if not at the items, `most`: the limit for a box,
//   `remains(state, free)`: pieces that shrink while a part is destroyed
import { nearest } from "./geometry.js";

const EPSILON = 1e-7; // some costs are no integers

export class Search {
  #failed = new Map(); // places without an improvement -> is that proven?

  constructor(problem, state, size) {
    this.problem = problem;
    this.state = state;
    this.start = this.cost;
    this.moves = 0;
    this.size = size;
  }

  get cost() {
    return this.problem.cost(this.state);
  }

  /** Whether nothing has helped at any place since the last improvement. */
  get isStuck() {
    return this.#open().length === 0;
  }

  get numbers() {
    const numbers = { ...this.problem.numbers(this.state), Moves: this.moves };
    // Costs below zero are something to collect.
    const better = Math.abs(100 * (1 - this.cost / this.start));
    // Single moves collect little.
    const more = better ? `+${better.toFixed(1)} %` : "0 %";
    if (this.start)
      numbers["Better than at the start"] =
        this.start < 0 ? more : `${Math.round(better)} %`;
    return numbers;
  }

  /** The places that the keyboard and the automatic search choose from. */
  get centers() {
    const { problem, state } = this;
    return (problem.centers ?? problem.items)(state).map(({ at }) => at);
  }

  /** Width and height of the picture. */
  get view() {
    const { problem, state } = this;
    return problem.view?.(state) ?? [problem.width, problem.height];
  }

  /** If it is stuck: whether every move was solved to the end. */
  get isProven() {
    return [...this.#failed.values()].every(Boolean);
  }

  resize(size) {
    this.size = size;
    this.retry();
  }

  /** Another code or size may help where nothing did before. */
  retry() {
    // A new map, as a running move still belongs to the old one.
    this.#failed = new Map();
  }

  /** What a click frees. */
  pick(point) {
    const { problem, state, size } = this;
    return this.#allow(
      problem.pick?.(state, point, size) ??
        nearest(problem.items(state), point, size),
    );
  }

  /** What is in a box, but not more than CP-SAT can solve in a moment. */
  pickBox([x1, y1, x2, y2]) {
    const { problem, state } = this;
    const inside = problem
      .items(state)
      .filter(({ at: [x, y] }) => x >= x1 && x <= x2 && y >= y1 && y <= y2);
    const middle = [(x1 + x2) / 2, (y1 + y2) / 2];
    const most = problem.most ?? problem.size.max;
    return this.#allow(nearest(inside, middle, most));
  }

  /** A random place that is still worth a try. */
  suggest(random = Math.random) {
    const open = this.#open();
    return open[Math.floor(random() * open.length)];
  }

  /**
   * Run the code of a move with a `CodeRunner`. Returns how much better the state
   * is now, whether it is another one, whether that is proven to be the best way
   * or the model has no solution, the seconds that took, and what else the code
   * has printed.
   */
  async improve(runner, free, point, code) {
    const { problem, state } = this;
    const printed = [];
    const failed = this.#failed;
    const values = Object.entries(problem.data(state, free)).map(
      ([name, value]) => `const ${name} = ${JSON.stringify(value)};`,
    );
    const solved = await runner.run(`${values.join(" ")}\n${code}`, (line) =>
      printed.push(line),
    );
    const answer = readAnswer(printed.pop());
    if (!problem.isValid(state, answer, free))
      throw new Error(
        `The last line that the code prints has to be ${problem.answer}.`,
      );
    const before = this.cost;
    this.state = problem.apply(state, answer, free);
    this.moves++;
    const difference = before - this.cost;
    const saved = Math.abs(difference) < EPSILON ? 0 : difference;
    const isBest = solved?.status === "OPTIMAL";
    if (saved > 0) this.#failed.clear();
    else failed.set(String(point), isBest);
    return {
      saved,
      isChanged: JSON.stringify(this.state) !== JSON.stringify(state),
      isBest,
      isImpossible: solved?.status === "INFEASIBLE",
      seconds: solved?.wallTime ?? 0,
      printed,
    };
  }

  #allow(ids) {
    return this.problem.allow?.(this.state, ids) ?? ids;
  }

  #open() {
    return this.centers.filter((at) => !this.#failed.has(String(at)));
  }
}

/** Readers may change the code, so it may print anything. */
function readAnswer(line) {
  try {
    return JSON.parse(line);
  } catch {
    return undefined;
  }
}
