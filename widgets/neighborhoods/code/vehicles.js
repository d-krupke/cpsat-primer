// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, weightedSum } from "cpsat";

// `tours` are lists of places that begin with the depot 0.
const model = new CpModel();
const isFree = new Set(free);
const distance = (a, b) =>
  Math.round(
    Math.hypot(places[a][0] - places[b][0], places[a][1] - places[b][1]),
  );
const loads = demand.map((d, i) => model.newIntVar(i ? d : 0, capacity));
const arcs = [];
function addArc(a, b, literal) {
  arcs.push([a, b, literal]);
  // Loads grow along a route, so no vehicle takes more than it can.
  if (a && b)
    model.add(loads[b].ge(loads[a].plus(demand[b]))).onlyEnforceIf(literal);
}

// Connections between customers that stay on their route are kept.
const now = new Set();
const leaving = new Set(places.keys());
const arriving = new Set(places.keys());
for (const tour of tours)
  tour.forEach((a, i) => {
    const b = tour[(i + 1) % tour.length];
    now.add(`${a} ${b}`);
    if (isFree.has(a) || isFree.has(b)) return;
    addArc(a, b, model.newConstant(1));
    if (a) leaving.delete(a);
    if (b) arriving.delete(b);
  });
for (const a of leaving)
  for (const b of arriving) {
    if (a === b || (now.has(`${a} ${b}`) && !isFree.has(a) && !isFree.has(b)))
      continue;
    const isUsed = model.newBoolVar(`${a} -> ${b}`);
    model.addHint(isUsed, now.has(`${a} ${b}`));
    addArc(a, b, isUsed);
  }
model.addMultipleCircuit(arcs);
model.minimize(
  weightedSum(
    arcs.map(([, , x]) => x),
    arcs.map(([a, b]) => distance(a, b)),
  ),
);

const solver = new CpSolver();
solver.parameters.maxTimeInSeconds = 2;
await solver.solve(model);
/** The tours along the arcs that the solution uses. */
function newTours() {
  const used = arcs.filter(([, , x]) => solver.value(x));
  const next = new Map(used.filter(([a]) => a));
  return used
    .filter(([a]) => !a)
    .map(([, first]) => {
      const tour = [0];
      for (let c = first; c; c = next.get(c)) tour.push(c);
      return tour;
    });
}
// Keep the tours if there is nothing new in time.
console.log(solver.hasSolution() ? newTours() : tours);
