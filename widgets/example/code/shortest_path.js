// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, weightedSum } from "cpsat";

// Define a weighted, directed graph with edge costs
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
const source = 0;
const target = 3;

// Add zero-cost loops for vertices not being the source or target
for (const v of [1, 2]) edges.push({ from: v, to: v, cost: 0 });

// Initialize CP-SAT model and variables
const model = new CpModel();
const vars = edges.map(({ from, to }) => model.newBoolVar(`e_${from}_${to}`));

// Define the circuit including a pseudo-edge from target to source
const circuit = edges.map(({ from, to }, i) => [from, to, vars[i]]);
circuit.push([target, source, true]);
model.addCircuit(circuit);

// Minimize total cost
const costs = edges.map(({ cost }) => cost);
model.minimize(weightedSum(vars, costs));

// Solve and extract the path
const solver = new CpSolver();
await solver.solve(model);
if (solver.hasSolution()) {
  const path = edges.filter(
    ({ from, to }, i) => solver.value(vars[i]) && from !== to,
  );
  console.log(
    "Path:",
    path.map(({ from, to }) => `${from} -> ${to}`),
  );
}
