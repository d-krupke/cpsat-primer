// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, CpSolverSolutionCallback } from "cpsat";

const model = new CpModel();
const x = model.newIntVar(0, 100, "x");
model.maximize(x);
const solver = new CpSolver();

class MySolutionCallback extends CpSolverSolutionCallback {
  onSolutionCallback() {
    const objective = this.objectiveValue; // Best solution value
    const bound = this.bestObjectiveBound; // Best bound
    console.log(`The current value of x is ${this.value(x)}`);
    if (Math.abs(objective - bound) < 10) this.stopSearch(); // Good enough
  }
}

await solver.solve(model, { solutionCallback: new MySolutionCallback() });
