// The background part of `client.js`, created in December 2026. The website
// build puts the files of `wasm/prebuilt/`, such as `cpsat.mjs`, next to this one.
import { hooks } from "./cp_model.js";
import { findStructure } from "./structure.js";

const library = new URL("cp_model.js", import.meta.url).href;
const show = (value) => {
  if (Array.isArray(value)) return `[${value.map(show).join(", ")}]`;
  if (value === null || typeof value !== "object") return String(value);
  return value instanceof Error ? String(value) : JSON.stringify(value);
};
const print = (...values) => postMessage({ line: values.map(show).join(" ") });
for (const name of ["log", "info", "debug", "warn", "error"])
  console[name] = print;

onmessage = async ({ data: code }) => {
  let solved;
  const started = [];
  hooks.onStarted = (status) => started.push(status);
  hooks.onSolved = ({ status, solution, wall_time }, model) => {
    solved = { status, solution: solution?.map(Number), wallTime: wall_time };
    solved.structure = findStructure(model, solution);
  };
  const source = code.replace(/(\bfrom\s*)(["'])cpsat\2/g, `$1"${library}"`);
  const url = URL.createObjectURL(
    new Blob([source], { type: "text/javascript" }),
  );
  try {
    await import(url);
    // Without `await` in the code, its results would end up in the next run.
    while (started.length) await started.shift();
    postMessage({ solved });
  } catch (error) {
    postMessage({ error: String(error).replace(/^Error: /, "") });
  } finally {
    URL.revokeObjectURL(url);
  }
};
