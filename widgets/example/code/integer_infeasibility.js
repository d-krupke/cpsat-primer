// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, LinearExpr } from "cpsat";

const model = new CpModel();
const x = model.newIntVar(-100, 100, "x");
const y = model.newIntVar(-100, 100, "y");

model.add(x.minus(y).eq(0));
model.add(LinearExpr.from(4).minus(x).eq(y.times(2)));

const solver = new CpSolver();
console.log(await solver.solve(model));
