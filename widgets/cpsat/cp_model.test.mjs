// Tests of the modelling interface with the real solver, created in December
// 2026. They need `dist/wasm/`; like the website build, they put it next to
// `cp_model.js`, but in a temporary folder.
import assert from "node:assert/strict";
import { cpSync, existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import { codeFor, readPython } from "../knapsack/code.js";
import { highlight } from "./editor.js";

const root = fileURLToPath(new URL("../../", import.meta.url));
const wasm = join(root, "dist", "wasm");
const skip = !existsSync(join(wasm, "cpsat.mjs")) && "dist/wasm is not built";
const folder = mkdtempSync(join(tmpdir(), "cpsat-widget-"));
after(() => rmSync(folder, { recursive: true }));
let library;
if (!skip) {
  cpSync(wasm, folder, { recursive: true });
  const target = join(folder, "cp_model.mjs");
  cpSync(join(root, "widgets", "cpsat", "cp_model.js"), target);
  library = await import(pathToFileURL(target));
}

test(
  "the example's code gives the result printed in the chapter",
  { skip },
  async () => {
    const chapter = readFileSync(join(root, "chapters", "intro.md"), "utf8");
    const code = codeFor(readPython(chapter))
      .replace(/^import .*$/m, "")
      .replaceAll("console.log", "print");
    const names = ["CpModel", "CpSolver", "weightedSum", "print"];
    const AsyncFunction = (async () => {}).constructor;
    const lines = [];
    const print = (...parts) => lines.push(parts);
    const { CpModel, CpSolver, weightedSum } = library;
    class QuietSolver extends CpSolver {
      logCallback = () => {};
    }
    const run = new AsyncFunction(...names, code);
    await run(CpModel, QuietSolver, weightedSum, print);
    assert.deepEqual(lines.at(-1), ["Total packed value:", 1161]);
  },
);

test("expressions, all comparisons, and constants", { skip }, async () => {
  // 2x + 3 <= 12, x >= y + 1, y == 2 leaves 3 <= x <= 4; the objective has an
  // offset, and x appears in it twice.
  const { CpModel, CpSolver, sum } = library;
  const model = new CpModel();
  const [x, y] = [model.newIntVar(0, 10, "x"), model.newIntVar(0, 10, "y")];
  model.add(x.times(2).plus(3).le(12));
  model.add(x.ge(y.plus(1)));
  model.add(y.eq(2));
  const solver = new CpSolver();
  model.maximize(sum([x, x, y], 5));
  assert.equal(await solver.solve(model), "OPTIMAL");
  assert.equal(solver.objectiveValue, 15);
  model.minimize(x.minus(y));
  await solver.solve(model);
  assert.equal(solver.value(x), 3);
  assert.equal(solver.value(x.minus(y).times(10)), 10);
  assert.equal(solver.objectiveValue, 1);
});

test("mistakes are explained", { skip }, async () => {
  const { CpModel, CpSolver, weightedSum } = library;
  const model = new CpModel();
  const x = model.newBoolVar("x");
  assert.throws(() => model.add(x), /comparison/);
  assert.throws(() => x.times(0.5), /whole numbers/);
  assert.throws(() => weightedSum([x], [1, 2]), /one coefficient/);
  model.add(x.ge(2));
  const solver = new CpSolver();
  assert.equal(await solver.solve(model), "INFEASIBLE");
  assert.throws(() => solver.value(x), /no solution.*INFEASIBLE/);
});

test("parameters and the log reach the solver", { skip }, async () => {
  const { CpModel, CpSolver } = library;
  const solver = new CpSolver();
  const lines = [];
  solver.logCallback = (line) => lines.push(line);
  solver.parameters.maxTimeInSeconds = 7;
  await solver.solve(new CpModel());
  assert.equal(lines.length, 0);
  solver.parameters.logSearchProgress = true;
  await solver.solve(new CpModel());
  assert.match(lines.join("\n"), /max_time_in_seconds: 7/);
  solver.parameters.noSuchParameter = 1;
  await assert.rejects(solver.solve(new CpModel()));
});

test("a solve without any answer has a status as well", { skip }, async () => {
  // The solver leaves out fields with default values, and UNKNOWN is one.
  const { CpModel, CpSolver, hooks } = library;
  const solver = new CpSolver();
  solver.parameters.maxTimeInSeconds = 0;
  const model = new CpModel();
  model.newBoolVar("x");
  let solved;
  hooks.onSolved = (response) => (solved = response);
  assert.equal(await solver.solve(model), "UNKNOWN");
  hooks.onSolved = undefined;
  assert.equal(solved.status, "UNKNOWN");
});

test("highlighting changes nothing but colors", () => {
  // Any other difference would shift the visible code against the cursor.
  const code = 'const a = "<b>"; // 1 & "2"\nfor (x of [1, 2e3]) `const ${a}`';
  const html = highlight(code);
  const text = html
    .replace(/<\/?span[^>]*>/g, "")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");
  assert.equal(text, code);
  assert.match(html, /<span class="k">const<\/span> a/);
  assert.match(html, /<span class="c1">\/\/ 1 &amp; "2"<\/span>/);
});
