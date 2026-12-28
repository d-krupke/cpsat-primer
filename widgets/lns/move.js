// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, weightedSum } from "cpsat";

// The map provides `cities` as [x, y], the current `tour` as a list of cities,
// and the cities around your click as `free`.
const distance = (a, b) =>
  Math.round(
    Math.hypot(cities[a][0] - cities[b][0], cities[a][1] - cities[b][1]),
  );
const next = new Map(tour.map((a, i) => [a, tour[(i + 1) % tour.length]]));

const model = new CpModel();
const arcs = [];
function addArc(from, to) {
  const isUsed = model.newBoolVar(`${from} -> ${to}`);
  model.addHint(isUsed, next.get(from) === to); // start with the current tour
  arcs.push([from, to, isUsed]);
  return isUsed;
}

// Connections without a free city stay, only their direction may change.
const loose = new Set(free);
for (const [a, b] of next) {
  if (free.includes(a) || free.includes(b)) loose.add(a).add(b);
  else model.addExactlyOne([addArc(a, b), addArc(b, a)]);
}
// All cities that lost a connection can be connected in any way.
for (const a of loose) for (const b of loose) if (a !== b) addArc(a, b);

model.addCircuit(arcs);
model.minimize(
  weightedSum(
    arcs.map(([, , isUsed]) => isUsed),
    arcs.map(([a, b]) => distance(a, b)),
  ),
);

const solver = new CpSolver();
solver.parameters.maxTimeInSeconds = 2;
await solver.solve(model);
if (solver.hasSolution())
  for (const [a, b, isUsed] of arcs) if (solver.value(isUsed)) next.set(a, b);

// The last printed line is the new tour for the map.
const newTour = [tour[0]];
while (newTour.length < tour.length) newTour.push(next.get(newTour.at(-1)));
console.log(newTour);
