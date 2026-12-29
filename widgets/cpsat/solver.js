// Solving models and reading solutions, created in December 2026.
//
// or-tools-wasm has a `CpSolver` as well. This one is for pages with a single
// thread: it reports the progress during the search instead of afterwards. It also
// returns plain numbers and explains typical mistakes. `ortools.js` is built by
// `wasm/build.sh`.
import { LinearExpr, solve, validate } from "./ortools.js";

/** A number, or the BigInt itself if a number could not store it exactly. */
const plain = (integer) =>
  Number.isSafeInteger(Number(integer)) ? Number(integer) : integer;

/** SatParameters may be written as in Python, too. */
const camelCase = (parameters) =>
  Object.fromEntries(
    Object.entries(parameters).map(([name, value]) => [
      name.replace(/_([a-z0-9])/g, (_, next) => next.toUpperCase()),
      value,
    ]),
  );

/**
 * For `worker.js`: `onStarted` gets the promise of every solve, `onLoaded` tells
 * that the solver is loaded and begins, `onSolved` gets the response and the model
 * once it is finished.
 */
export const hooks = {
  onStarted: undefined,
  onLoaded: undefined,
  onSolved: undefined,
};

/** What a solver and a solution callback both know about the last solution. */
class Answer {
  /** CpSolverResponse in camel case, with BigInts for 64-bit integers. */
  responseProto;
  isSolving = false;

  hasSolution() {
    return ["OPTIMAL", "FEASIBLE"].includes(this.responseProto?.status);
  }
  /** The value of an expression: a number, or a BigInt if it is beyond 2^53. */
  value(expression) {
    const { solution = [] } = this.#solved();
    const { terms, offset } = LinearExpr.from(expression);
    const parts = [...terms].map(([index, coeff]) => [solution[index], coeff]);
    parts.push([1n, offset]);
    // Integers are BigInts here, only fractions are numbers.
    return parts.some(([, coeff]) => typeof coeff === "number")
      ? parts.reduce((sum, [x, coeff]) => sum + Number(x) * Number(coeff), 0)
      : plain(parts.reduce((sum, [x, coeff]) => sum + x * coeff, 0n));
  }
  booleanValue(literal) {
    return typeof literal === "boolean" ? literal : this.value(literal) !== 0;
  }
  get objectiveValue() {
    // Not `??`: the solver writes -0 for the value 0 if it maximizes.
    return this.#solved().objectiveValue || 0;
  }
  get bestObjectiveBound() {
    return this.responseProto?.bestObjectiveBound || 0;
  }
  get wallTime() {
    return this.responseProto?.wallTime ?? 0;
  }
  get userTime() {
    return this.responseProto?.userTime ?? 0;
  }
  get deterministicTime() {
    return this.responseProto?.deterministicTime ?? 0;
  }
  get numBooleans() {
    return this.#count("numBooleans");
  }
  get numConflicts() {
    return this.#count("numConflicts");
  }
  get numBranches() {
    return this.#count("numBranches");
  }
  get numBinaryPropagations() {
    return this.#count("numBinaryPropagations");
  }
  get numIntegerPropagations() {
    return this.#count("numIntegerPropagations");
  }
  #count(name) {
    return plain(this.responseProto?.[name] ?? 0);
  }
  #solved() {
    if (this.isSolving)
      throw new Error("Still solving. Write `await` before `solver.solve(…)`.");
    if (!this.hasSolution()) {
      const status = this.responseProto?.status ?? "UNKNOWN";
      throw new Error(`There is no solution, the status is ${status}.`);
    }
    return this.responseProto;
  }
}

/** Override `onSolutionCallback` and pass an instance to `CpSolver.solve`. */
export class CpSolverSolutionCallback extends Answer {
  /** Set by `CpSolver` while it is solving. */
  stopSearch = () => {};
  /** Called for every new solution, must not be async. */
  onSolutionCallback() {}
}

export class CpSolver extends Answer {
  /** SatParameters, for example `maxTimeInSeconds` or `max_time_in_seconds`. */
  parameters = {};
  /** Gets the log line by line if `parameters.logSearchProgress` is set. */
  logCallback = (line) => console.log(line);
  /** Gets every improvement of the objective's bound. */
  bestBoundCallback = undefined;
  #stop;

  /** Returns the status, for example "OPTIMAL". */
  solve(model, options = {}) {
    const status = this.#solve(model, options);
    hooks.onStarted?.(status);
    return status;
  }
  async #solve(model, { solutionCallback }) {
    const { logSearchProgress, ...parameters } = camelCase(this.parameters);
    // Remembers how to stop, then calls the user's function.
    const listen = (callback) => (value, stop) => {
      this.#stop = stop;
      callback(value);
    };
    const events = {
      onLog: logSearchProgress && listen((line) => this.logCallback(line)),
      onBound:
        this.bestBoundCallback &&
        listen((bound) => this.bestBoundCallback(bound)),
      onSolution:
        solutionCallback &&
        listen((response) => {
          solutionCallback.responseProto = response;
          solutionCallback.stopSearch = this.#stop;
          solutionCallback.onSolutionCallback();
        }),
    };
    const proto = model.modelProto;
    this.responseProto = undefined;
    this.isSolving = true;
    try {
      if (hooks.onLoaded) {
        await validate({}); // the first use of the solver loads it
        hooks.onLoaded();
      }
      this.responseProto = await solve(proto, parameters, events);
    } finally {
      this.isSolving = false;
      this.#stop = undefined;
    }
    hooks.onSolved?.(this.responseProto, proto);
    return this.statusName();
  }
  /**
   * End the current solve with the best solution so far. The solver blocks its
   * thread, so this only has an effect when called from one of the callbacks.
   */
  stopSearch() {
    this.#stop?.();
  }
  statusName() {
    return this.responseProto?.status ?? "UNKNOWN";
  }
  get solutionInfo() {
    return this.responseProto?.solutionInfo ?? "";
  }
  /** Indices of assumptions that cannot all be true; `-i - 1` negates `i`. */
  sufficientAssumptionsForInfeasibility() {
    return this.responseProto?.sufficientAssumptionsForInfeasibility ?? [];
  }
  /** The summary that Python's `response_stats` returns. */
  responseStats() {
    return this.responseProto?.statistics ?? "";
  }
}
