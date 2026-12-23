// CP-SAT in the browser, created in December 2026.
//
//   import { solve } from "./cpsat.mjs";
//   const response = await solve(
//     {
//       variables: [{ name: "x", domain: [0, 10] }],
//       objective: { vars: [0], coeffs: [-1] },
//     },
//     { max_time_in_seconds: 5 },
//     { onLog: (line) => console.log(line) },
//   );
//   response.status; // "OPTIMAL"
//   response.solution; // ["10"], strings because the values are 64 bit
//
// Model, parameters, and response are the JSON forms of CpModelProto,
// SatParameters, and CpSolverResponse with the field names of OR-Tools.
//
// While solving, `onLog(line, stop)`, `onSolution(response, stop)`, and
// `onBound(bound, stop)` report progress; calling `stop()` in them ends the
// solve with the best solution so far. They must not be async.
//
// The solver blocks while it runs, so call this from a web worker and terminate
// the worker to stop from outside. There is always just one solver thread, in which
// all search strategies take turns unless `interleave_search` is false.
import createCore from "./cpsat_core.mjs";

let core;

/** Call a function of `cpsat_wasm.cc` with texts, which returns a text. */
async function call(name, texts, onEvent = undefined) {
  core ??= createCore();
  const module = await core.catch((error) => {
    core = undefined; // a failed download may be tried again
    throw new Error(
      "CP-SAT could not be loaded. Check your connection and try again.",
      { cause: error },
    );
  });
  module.onEvent = onEvent;
  let text;
  try {
    // Emscripten's `ccall` would put texts on the stack, which is too small for
    // large models.
    const pointers = texts.map((item) => module.stringToNewUTF8(item));
    text = module.UTF8ToString(module[`_${name}`](...pointers));
    pointers.forEach((pointer) => module._free(pointer));
  } catch (error) {
    core = undefined; // the memory of a crashed module is not usable
    throw new Error(
      "CP-SAT crashed. The model may be too large for a browser.",
      { cause: error },
    );
  }
  if (text.startsWith("!")) throw new Error(text.slice(1));
  return text;
}

export async function solve(model, parameters = {}, events = {}) {
  const { onLog, onSolution, onBound } = events;
  const listeners = {
    log: onLog,
    solution:
      onSolution && ((text, stop) => onSolution(JSON.parse(text), stop)),
    bound: onBound && ((text, stop) => onBound(Number(text), stop)),
  };
  let stopped = false;
  let failure;
  const stop = () => {
    stopped = true;
  };
  const onEvent = (kind, text) => {
    if (failure) return true;
    try {
      listeners[kind](text, stop);
    } catch (error) {
      // An exception must not skip the solver's own cleanup, so stop it first.
      failure = { error };
    }
    return stopped || Boolean(failure);
  };
  const wanted = Object.keys(listeners).filter((kind) => listeners[kind]);
  const texts = [
    JSON.stringify(model),
    JSON.stringify({ ...parameters, log_search_progress: Boolean(onLog) }),
    wanted.join(" "),
  ];
  const text = await call("cpsat_solve", texts, onEvent);
  if (failure) throw failure.error;
  return JSON.parse(text);
}

/** What is wrong with a model, or an empty text. */
export const validate = (model) =>
  call("cpsat_validate", [JSON.stringify(model)]);

/** OR-Tools' summary of a model. */
export const describeModel = (model) =>
  call("cpsat_model_stats", [JSON.stringify(model)]);

/** OR-Tools' summary of a response. */
export const describeResponse = (response, hasObjective = true) =>
  call("cpsat_response_stats", [
    JSON.stringify(response),
    hasObjective ? "objective" : "",
  ]);
