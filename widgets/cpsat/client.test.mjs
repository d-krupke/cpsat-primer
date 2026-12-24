// Tests how many solvers a page keeps, created in December 2026. The browser tests
// have the real workers.
import assert from "node:assert/strict";
import { test } from "node:test";
import { CodeRunner } from "./client.js";

const alive = new Set();
/** Answers at once, except to "wait". */
globalThis.Worker = class {
  constructor() {
    alive.add(this);
  }
  postMessage(code) {
    if (code !== "wait") queueMicrotask(() => this.onmessage({ data: {} }));
  }
  terminate() {
    alive.delete(this);
  }
};

test("only the last used solvers stay loaded, and never less than run", async () => {
  // Every widget has a solver. Readers who try many should not run out of memory.
  const runners = Array.from({ length: 6 }, () => new CodeRunner());
  for (const runner of runners) await runner.run("");
  assert.equal(alive.size, 3);
  await runners[0].run(""); // loads again
  assert.equal(alive.size, 3);

  const running = runners.map((runner) => runner.run("wait"));
  assert.equal(alive.size, 6); // nothing that runs is stopped
  for (const runner of runners) runner.stop();
  const results = await Promise.allSettled(running);
  assert.ok(results.every(({ reason }) => reason.name === "AbortError"));
  assert.equal(alive.size, 0);
});
