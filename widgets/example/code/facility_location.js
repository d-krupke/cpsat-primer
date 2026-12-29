// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, sum, weightedSum } from "cpsat";

// 1. Parameters
const openingCosts = [100, 200, 150]; // for every facility
const servingCosts = [
  [10, 20, 30], // for every customer, if served by the first facility
  [15, 25, 35],
  [20, 30, 40],
];
const customers = [0, 1, 2];

const model = new CpModel();

// 2. Decision variables
const isOpen = openingCosts.map((_, i) => model.newBoolVar(`y_${i + 1}`));
const serves = servingCosts.map((costs, i) =>
  costs.map((_, j) => model.newBoolVar(`x_${i + 1}_${j + 1}`)),
);

// 3. Objective function
model.minimize(
  weightedSum(
    [...isOpen, ...serves.flat()],
    [...openingCosts, ...servingCosts.flat()],
  ),
);

// 4. Constraints
// Each customer must be served by exactly one open facility.
for (const j of customers) model.add(sum(serves.map((row) => row[j])).eq(1));
// A customer can only be served by a facility if that facility is open.
serves.forEach((row, i) => {
  for (const served of row) model.add(served.le(isOpen[i]));
});

// Solve the model
const solver = new CpSolver();
await solver.solve(model);
console.log("Total cost:", solver.objectiveValue);
