// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, sum } from "cpsat";

// plan[p][d] is 0 (free), 1 (early), 2 (late), or 3 (night).
const model = new CpModel();
const isFree = new Set(free);
const x = plan.map((row, p) =>
  row.map((now, d) =>
    [0, 1, 2, 3].map((s) => {
      if (!isFree.has(`${p}-${d}`)) return model.newConstant(+(now === s));
      const variable = model.newBoolVar(`${p} ${d} ${s}`);
      model.addHint(variable, now === s);
      return variable;
    }),
  ),
);
const costs = [];
/** How far an expression is outside of low..high. */
function outside(expression, low, high, cost) {
  const by = model.newIntVar(0, 100);
  model.add(expression.plus(by).ge(low));
  model.add(expression.minus(by).le(high));
  costs.push(by.times(cost));
}
x.forEach((row) => {
  row.forEach((day, d) => {
    model.addExactlyOne(day);
    if (!d) return;
    // The next shift may not start earlier, except after a free day.
    const before = row[d - 1];
    model.addAtMostOne([before[2], day[1]]);
    model.addAtMostOne([before[3], day[1]]);
    model.addAtMostOne([before[3], day[2]]);
  });
  // A free day after at most five working days
  for (let d = 5; d < row.length; d++)
    model.addAtLeastOne(row.slice(d - 5, d + 1).map((day) => day[0]));
  const freeDays = sum(row.map((day) => day[0]));
  outside(freeDays, row.length - fair[1], row.length - fair[0], 3);
});
demand.forEach((day, d) => {
  for (const s of [1, 2, 3])
    outside(sum(x.map((row) => row[d][s])), day[s], day[s], 10);
});
for (const [p, d] of wishes) costs.push(x[p][d][0].times(-5));
model.minimize(sum(costs));

const solver = new CpSolver();
solver.parameters.maxTimeInSeconds = 2;
await solver.solve(model);
// Keep the plan if there is nothing new in time.
const shift = (day) => day.findIndex((v) => solver.value(v));
console.log(solver.hasSolution() ? x.map((row) => row.map(shift)) : plan);
