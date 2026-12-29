// Runs the example's code with the real solver, created in December 2026.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { library, skip } from "../cpsat/testing.mjs";
import { codeFor, readPython } from "./code.js";

test(
  "the example's code gives the result printed in the chapter",
  { skip },
  async () => {
    const file = new URL("../../chapters/intro.md", import.meta.url);
    const chapter = readFileSync(file, "utf8");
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
