// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, weightedSum } from "cpsat";

const model = new CpModel();
const distance = (a, b) =>
  Math.round(
    Math.hypot(places[a][0] - places[b][0], places[a][1] - places[b][1]),
  );
const next = new Map(tour.map((a, i) => [a, tour[(i + 1) % tour.length]]));
const arcs = [];
function addArc(a, b) {
  const isUsed = model.newBoolVar(`${a} -> ${b}`);
  // An arc from a place to itself means that the tour leaves it out.
  model.addHint(isUsed, a === b ? !next.has(a) : next.get(a) === b);
  arcs.push([a, b, isUsed]);
  return isUsed;
}

// Connections without a free place stay, only their direction may change.
const loose = new Set([0, ...free]);
for (const [a, b] of next) {
  if (free.includes(a) || free.includes(b)) loose.add(a).add(b);
  else model.addExactlyOne([addArc(a, b), addArc(b, a)]);
}
const known = new Set(arcs.map(([a, b]) => `${a} ${b}`));
for (const a of loose)
  for (const b of loose)
    if (a !== b ? !known.has(`${a} ${b}`) : free.includes(a)) addArc(a, b);
model.addCircuit(arcs);

const literals = arcs.map(([, , isUsed]) => isUsed);
const lengths = arcs.map(([a, b]) => distance(a, b));
model.add(weightedSum(literals, lengths).le(budget));
// The most valuable places, and among equally good tours the shortest. A prize
// counts more than any length, as no tour is longer than the budget.
const worth = arcs.map(
  ([a, b], i) => (a === b ? 0 : (budget + 1) * prizes[b]) - lengths[i],
);
model.maximize(weightedSum(literals, worth));

const solver = new CpSolver();
solver.parameters.maxTimeInSeconds = 2;
await solver.solve(model);
// Keep the tour if there is nothing new in time.
const chosen = solver.hasSolution()
  ? new Map(arcs.filter(([, , x]) => solver.value(x)))
  : next;
const newTour = [0];
while (chosen.get(newTour.at(-1))) newTour.push(chosen.get(newTour.at(-1)));
console.log(newTour);
