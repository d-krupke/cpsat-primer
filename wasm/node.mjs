// Lets Node run the files for browsers in tests. Created in December 2026.
// Import it first: it imitates a web worker on a page like ours, with one thread.
import { readFile } from "node:fs/promises";

globalThis.WorkerGlobalScope ??= class {};
globalThis.self ??= globalThis;
globalThis.crossOriginIsolated = false;
const { fetch } = globalThis;
globalThis.fetch = async (url, options) => {
  if (!String(url).startsWith("file:")) return fetch(url, options);
  const headers = { "Content-Type": "application/wasm" };
  return new Response(await readFile(new URL(url)), { headers });
};
