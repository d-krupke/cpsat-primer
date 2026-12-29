// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, weightedSum } from "cpsat";

// some basic model
const model = new CpModel();
const x = model.newIntVar(-100, 100, "x");
const y = model.newIntVar(-100, 100, "y");
const z = model.newIntVar(-100, 100, "z");
model.add(weightedSum([x, y, z], [1, 10, -2]).le(100));

// Define the objectives
const firstObjective = weightedSum([x, y], [30, 50]);
const secondObjective = weightedSum([x, y, z], [10, 20, 30]);

// Optimize for the first objective
model.maximize(firstObjective);
const solver = new CpSolver();
await solver.solve(model);
console.log("First objective:", solver.objectiveValue);

// Fix the first objective and optimize for the second
model.add(firstObjective.eq(solver.objectiveValue));
model.minimize(secondObjective);
await solver.solve(model);
console.log("Second objective:", solver.objectiveValue);
