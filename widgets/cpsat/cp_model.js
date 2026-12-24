// CP-SAT for JavaScript, what the editable examples import from "cpsat".
// Created in December 2026.
//
//   import { CpModel, CpSolver, sum, weightedSum } from "cpsat";
//   const model = new CpModel();
//   const x = model.newIntVar(0, 10, "x");
//   const y = model.newBoolVar("y");
//   model.add(sum([x, y.times(3)]).le(12)).onlyEnforceIf(y.not());
//   model.maximize(x.plus(y));
//   const solver = new CpSolver();
//   solver.parameters.logSearchProgress = true;
//   await solver.solve(model); // "OPTIMAL"
//   solver.value(x);
//
// It follows Python's `cp_model` in camel case, `add_no_overlap` is
// `addNoOverlap`. Where JavaScript needs something else, the names are those of
// or-tools-wasm by Axel Wickman, so that code can move between the two. Statuses
// and search strategies are texts such as "OPTIMAL".
export { Domain } from "./domain.js";
export {
  BoundedLinearExpr,
  IntVar,
  LinearExpr,
  sum,
  weightedSum,
} from "./expressions.js";
export { Constraint, IntervalVar } from "./handles.js";
export { CpModel } from "./model.js";
export {
  CpSolver,
  CpSolverSolutionCallback,
  hooks,
  modelStats,
  validateModel,
} from "./solver.js";
