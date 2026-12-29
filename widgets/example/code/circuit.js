// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, weightedSum } from "cpsat";

// Directed graph with weighted edges
const edges = [
  { from: 0, to: 1, cost: 13 },
  { from: 1, to: 0, cost: 17 },
  { from: 1, to: 2, cost: 16 },
  { from: 2, to: 1, cost: 19 },
  { from: 0, to: 2, cost: 22 },
  { from: 2, to: 0, cost: 14 },
  { from: 3, to: 0, cost: 15 },
  { from: 3, to: 1, cost: 28 },
  { from: 3, to: 2, cost: 25 },
  { from: 0, to: 3, cost: 24 },
  { from: 1, to: 3, cost: 11 },
  { from: 2, to: 3, cost: 27 },
];

// Initialize CP-SAT model
const model = new CpModel();

// Boolean variables for each edge
const vars = edges.map(({ from, to }) => model.newBoolVar(`e_${from}_${to}`));

// Circuit constraint for a single tour
model.addCircuit(edges.map(({ from, to }, i) => [from, to, vars[i]]));

// Objective function to minimize total cost
const costs = edges.map(({ cost }) => cost);
model.minimize(weightedSum(vars, costs));

// Solve model
const solver = new CpSolver();
await solver.solve(model);
if (solver.hasSolution()) {
  const tour = edges.filter((_, i) => solver.value(vars[i]));
  console.log(
    "Tour:",
    tour.map(({ from, to }) => `${from} -> ${to}`),
  );
}
