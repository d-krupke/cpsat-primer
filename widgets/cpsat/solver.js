// Solving models and reading solutions, created in December 2026. The solver
// itself is `cpsat.mjs` from `wasm/`, which works with protobuf's JSON form.
import { LinearExpr } from "./expressions.js";
import { add, fromJson, multiply } from "./integers.js";
import { describeModel, describeResponse, solve, validate } from "./cpsat.mjs";

/**
 * For `worker.js`: `onStarted` gets the promise of every solve, `onSolved` the
 * response and the model once it is finished.
 */
export const hooks = { onStarted: undefined, onSolved: undefined };

/** What a solver and a solution callback both know about the last solution. */
class Answer {
  /** The JSON form of CpSolverResponse. */
  responseProto;
  isSolving = false;

  hasSolution() {
    return ["OPTIMAL", "FEASIBLE"].includes(this.responseProto?.status);
  }
  /** The value of an expression: a number, or a BigInt if it is beyond 2^53. */
  value(expression) {
    const { solution = [] } = this.#solved();
    const { terms, offset } = LinearExpr.from(expression);
    let value = offset;
    for (const [{ index }, coeff] of terms)
      value = add(value, multiply(fromJson(solution[index]), coeff));
    return value;
  }
  booleanValue(literal) {
    return typeof literal === "boolean" ? literal : this.value(literal) !== 0;
  }
  get objectiveValue() {
    // Not `??`: the solver writes -0 for the value 0 if it maximizes.
    return this.#solved().objective_value || 0;
  }
  get bestObjectiveBound() {
    return this.responseProto?.best_objective_bound || 0;
  }
  get wallTime() {
    return this.responseProto?.wall_time ?? 0;
  }
  get userTime() {
    return this.responseProto?.user_time ?? 0;
  }
  get deterministicTime() {
    return this.responseProto?.deterministic_time ?? 0;
  }
  get numBooleans() {
    return this.#count("num_booleans");
  }
  get numConflicts() {
    return this.#count("num_conflicts");
  }
  get numBranches() {
    return this.#count("num_branches");
  }
  get numBinaryPropagations() {
    return this.#count("num_binary_propagations");
  }
  get numIntegerPropagations() {
    return this.#count("num_integer_propagations");
  }
  #count(name) {
    return fromJson(this.responseProto?.[name] ?? 0);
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
  /** SatParameters in camel case, for example `maxTimeInSeconds`. */
  parameters = {};
  /** Gets the log line by line if `parameters.logSearchProgress` is set. */
  logCallback = (line) => console.log(line);
  /** Gets every improvement of the objective's bound. */
  bestBoundCallback = undefined;
  #stop;
  #hasObjective = false;

  /** Returns the status, for example "OPTIMAL". */
  solve(model, options = {}) {
    const status = this.#solve(model, options);
    hooks.onStarted?.(status);
    return status;
  }
  async #solve(model, { solutionCallback }) {
    const { logSearchProgress, ...parameters } = this.parameters;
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
    this.responseProto = undefined;
    this.isSolving = true;
    this.#hasObjective = model.hasObjective();
    try {
      const response = await solve(model.proto, parameters, events);
      // The solver leaves out fields with default values.
      this.responseProto = { status: "UNKNOWN", ...response };
    } finally {
      this.isSolving = false;
      this.#stop = undefined;
    }
    hooks.onSolved?.(this.responseProto, model.proto);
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
    return this.responseProto?.solution_info ?? "";
  }
  /** Indices of assumptions that cannot all be true, see `literalIndex`. */
  sufficientAssumptionsForInfeasibility() {
    return (
      this.responseProto?.sufficient_assumptions_for_infeasibility ?? []
    ).map(Number);
  }
  /** The summary that Python's `response_stats` returns, but as a promise. */
  async responseStats() {
    return describeResponse(this.responseProto ?? {}, this.#hasObjective);
  }
}

/** What is wrong with a model, or an empty text. */
export const validateModel = (model) => validate(model.proto);
/** The number of variables and constraints of each kind as text. */
export const modelStats = (model) => describeModel(model.proto);
