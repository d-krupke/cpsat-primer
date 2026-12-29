// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, sum, weightedSum } from "cpsat";

// `hole` are the triangles [a, b, c] to replace, corners are numbers of `points`.
const turn = (a, b, c) =>
  (points[b][0] - points[a][0]) * (points[c][1] - points[a][1]) -
  (points[b][1] - points[a][1]) * (points[c][0] - points[a][0]);
const length = (a, b) =>
  Math.round(
    10 * Math.hypot(points[a][0] - points[b][0], points[a][1] - points[b][1]),
  );
/** The three sides, always in the same sense of rotation. */
const around = ([a, b, c]) =>
  turn(a, b, c) > 0
    ? [
        [a, b],
        [b, c],
        [c, a],
      ]
    : [
        [a, c],
        [c, b],
        [b, a],
      ];
const isEmpty = (triangle) =>
  points.every(
    (_, p) =>
      triangle.includes(p) ||
      !around(triangle).every(([a, b]) => turn(a, b, p) >= 0),
  );

// All triangles without a point inside could be used.
const corners = [...new Set(hole.flat())].sort((a, b) => a - b);
const triangles = [];
for (const a of corners)
  for (const b of corners)
    for (const c of corners)
      if (a < b && b < c && turn(a, b, c) && isEmpty([a, b, c]))
        triangles.push([a, b, c]);

const model = new CpModel();
const isNow = new Set(hole.map(String));
const isUsed = triangles.map((triangle) => {
  const variable = model.newBoolVar(`${triangle}`);
  model.addHint(variable, isNow.has(`${triangle}`));
  return variable;
});

// Every side needs a triangle on both sides, except for the rim of the hole.
const left = new Map();
triangles.forEach((triangle, i) => {
  for (const side of around(triangle)) {
    if (!left.has(`${side}`)) left.set(`${side}`, []);
    left.get(`${side}`).push(isUsed[i]);
  }
});
const sides = new Set(hole.flatMap(around).map(String));
for (const a of corners)
  for (const b of corners) {
    if (a >= b) continue;
    const [one, other] = [`${[a, b]}`, `${[b, a]}`];
    const difference = sides.has(one) - sides.has(other);
    const [here, there] = [left.get(one) ?? [], left.get(other) ?? []];
    if (!here.length && !there.length) continue;
    model.add(sum(here).minus(sum(there)).eq(difference));
    if (here.length) model.addAtMostOne(here);
    if (there.length) model.addAtMostOne(there);
  }
const lengths = triangles.map((t) =>
  around(t).reduce((all, [a, b]) => all + length(a, b), 0),
);
model.minimize(weightedSum(isUsed, lengths));

const solver = new CpSolver();
solver.parameters.maxTimeInSeconds = 2;
await solver.solve(model);
// Keep the triangles if there is nothing new in time.
const isNew = (_, i) => solver.value(isUsed[i]);
console.log(solver.hasSolution() ? triangles.filter(isNew) : hole);
