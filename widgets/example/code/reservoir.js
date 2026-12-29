// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, LinearExpr } from "cpsat";

const model = new CpModel();
const a = model.newIntVar(0, 100, "a"); // kg produced by machine A

const times = [1, 2, 3]; // A produces, the third machine consumes, B produces
const levelChanges = [a, -30, LinearExpr.from(100).minus(a)];
model.addReservoirConstraint(times, levelChanges, 0, 100);
model.minimize(a);
