// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, weightedSum } from "cpsat";

const model = new CpModel();
const x = isIn.map((now, i) => {
  if (!free.includes(i)) return model.newConstant(+now);
  const variable = model.newBoolVar(`item ${i}`);
  model.addHint(variable, now);
  return variable;
});
const used = weightedSum(
  x,
  items.map((item) => item.weight),
);
model.add(used.le(capacity));
model.maximize(
  weightedSum(
    x,
    items.map((item) => item.value),
  ),
);

const solver = new CpSolver();
solver.parameters.maxTimeInSeconds = 2;
await solver.solve(model);
// Keep the items if there is nothing new in time.
const isNew = (variable) => solver.value(variable) === 1;
console.log(solver.hasSolution() ? x.map(isNew) : isIn);
