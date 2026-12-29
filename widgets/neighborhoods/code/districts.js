// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, sum, weightedSum } from "cpsat";

// district[c] of every area c, its neighbors beside[c], and the free ones.
const model = new CpModel();
const all = Array.from({ length: count }, (_, d) => d);
const isFree = new Set(free);
// Only districts that touch the hole can get a part of it.
const near = new Set(
  free.flatMap((c) => [c, ...beside[c]]).map((c) => district[c]),
);
const x = new Map(
  free.map((c) => [
    c,
    all.map((d) => {
      if (!near.has(d)) return model.newConstant(0);
      const variable = model.newBoolVar(`${c} in ${d}`);
      model.addHint(variable, district[c] === d);
      return variable;
    }),
  ]),
);
for (const choice of x.values()) model.addExactlyOne(choice);

// The fixed areas of a district may be in several parts. The largest one is its
// root; everything else has to reach it over neighbors with a lower rank.
const part = new Map();
const parts = [];
district.forEach((d, start) => {
  if (isFree.has(start) || part.has(start)) return;
  const areas = [start];
  part.set(start, parts.length);
  for (const c of areas)
    for (const b of beside[c])
      if (!isFree.has(b) && !part.has(b) && district[b] === d) {
        part.set(b, parts.length);
        areas.push(b);
      }
  parts.push({ d, areas });
});
const roots = new Set(
  all.map((d) => {
    const own = parts.filter((p) => p.d === d);
    return own.sort((a, b) => b.areas.length - a.areas.length)[0];
  }),
);
const most = free.length + parts.length;
const newRank = (p) =>
  model.newIntVar(p && roots.has(p) ? 0 : 1, p && roots.has(p) ? 0 : most);
const rankOfPart = parts.map(newRank);
const rank = new Map(free.map((c) => [c, newRank()]));
for (const c of free) {
  const parents = [];
  const around = new Set(
    beside[c].filter((b) => !isFree.has(b)).map((b) => part.get(b)),
  );
  for (const p of around) {
    const isParent = model.newBoolVar();
    model.addImplication(isParent, x.get(c)[parts[p].d]);
    model.add(rank.get(c).gt(rankOfPart[p])).onlyEnforceIf(isParent);
    parents.push(isParent);
  }
  for (const b of beside[c].filter((b) => isFree.has(b))) {
    const isParent = model.newBoolVar();
    for (const d of near)
      model.addBoolOr([isParent.not(), x.get(c)[d].not(), x.get(b)[d]]);
    model.add(rank.get(c).gt(rank.get(b))).onlyEnforceIf(isParent);
    parents.push(isParent);
  }
  model.addExactlyOne(parents);
}
parts.forEach((p, i) => {
  if (roots.has(p)) return;
  const around = new Set(
    p.areas.flatMap((c) => beside[c]).filter((b) => isFree.has(b)),
  );
  model.addExactlyOne(
    [...around].map((b) => {
      const isParent = model.newBoolVar();
      model.addImplication(isParent, x.get(b)[p.d]);
      model.add(rankOfPart[i].gt(rank.get(b))).onlyEnforceIf(isParent);
      return isParent;
    }),
  );
});

// Borders are between areas of different districts.
const [cuts, lengths] = [[], []];
for (const [a, b, length] of pairs) {
  if (!isFree.has(a) && !isFree.has(b)) continue;
  const isBorder = model.newBoolVar();
  cuts.push(isBorder);
  lengths.push(length);
  const inside = (c, d) => (isFree.has(c) ? x.get(c)[d] : +(district[c] === d));
  for (const d of near)
    for (const [i, j] of [
      [a, b],
      [b, a],
    ])
      model.add(sum([inside(i, d), isBorder.times(-1)]).le(inside(j, d)));
}
// Everybody too many or too few costs as much as `penalty` units of border.
const everybody = people.reduce((n, p) => n + p, 0);
const wrong = all.map((d) => {
  const fixed = people.reduce(
    (n, p, c) => n + (!isFree.has(c) && district[c] === d ? p : 0),
    0,
  );
  const size = weightedSum(
    free.map((c) => x.get(c)[d]),
    free.map((c) => people[c]),
  ).plus(fixed);
  const by = model.newIntVar(0, everybody);
  model.add(size.plus(by).ge(low));
  model.add(size.minus(by).le(high));
  return by;
});
model.minimize(weightedSum(cuts, lengths).plus(sum(wrong).times(penalty)));

const solver = new CpSolver();
solver.parameters.maxTimeInSeconds = 2;
await solver.solve(model);
const answer = [...district]; // stays if there is nothing new in time
if (solver.hasSolution())
  for (const c of free) answer[c] = x.get(c).findIndex((v) => solver.value(v));
console.log(answer);
