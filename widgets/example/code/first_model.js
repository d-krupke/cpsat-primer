// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver } from "cpsat";

const model = new CpModel();

// Variables
const x = model.newIntVar(0, 100, "x");
const y = model.newIntVar(0, 100, "y");

// Constraints
model.add(x.plus(y).le(30));

// Objective
model.maximize(x.times(30).plus(y.times(50)));

// Solve
const solver = new CpSolver();
const status = await solver.solve(model);

// Print the solver status and the optimal solution.
console.log(status);
console.log(`x=${solver.value(x)},  y=${solver.value(y)}`);
