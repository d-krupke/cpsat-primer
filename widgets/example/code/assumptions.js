// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver } from "cpsat";

const model = new CpModel();

// Integer variables
const x = model.newIntVar(0, 100, "x");
const y = model.newIntVar(0, 100, "y");
const z = model.newIntVar(0, 100, "z");

// Constraints
const indicator1 = model.newBoolVar("Indicator 1: x + y <= 4");
model.add(x.plus(y).le(4)).onlyEnforceIf(indicator1);
const indicator2 = model.newBoolVar("Indicator 2: x + z <= 2");
model.add(x.plus(z).le(2)).onlyEnforceIf(indicator2);
const indicator3 = model.newBoolVar("Indicator 3: z >= 4");
model.add(z.ge(4)).onlyEnforceIf(indicator3);

// Assumptions
model.addAssumptions([indicator1, indicator2, indicator3]);

// Solve
const solver = new CpSolver();
console.log(await solver.solve(model));

console.log("Minimal unsat core:");
for (const index of solver.sufficientAssumptionsForInfeasibility())
  console.log(`${index}: '${model.getIntVarFromProtoIndex(index).name}'`);
