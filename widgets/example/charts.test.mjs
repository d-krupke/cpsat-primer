// Created in December 2026: the stored charts belong to the current examples.
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { test } from "node:test";
import { runCode, skip } from "../cpsat/testing.mjs";
import { CHARTS } from "./charts.js";

const stored = Object.entries(CHARTS).filter(([, { draw }]) => draw);
for (const [name, { part, caption }] of stored)
  test(`the chart of ${name} is up to date`, { skip }, async () => {
    const file = (type) => new URL(`code/${name}.${type}`, import.meta.url);
    const print = console.log;
    console.log = () => {};
    const structure = await runCode(readFileSync(file("js"), "utf8")).finally(
      () => (console.log = print),
    );
    assert.ok(structure[part].length, "has something to show");
    assert.ok(caption(structure));
    if (process.env.UPDATE_CHARTS)
      writeFileSync(file("json"), `${JSON.stringify(structure, null, 2)}\n`);
    assert.deepEqual(JSON.parse(readFileSync(file("json"), "utf8")), structure);
  });
