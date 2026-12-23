// CP-SAT in the browser, created in December 2026.
//
//   import { solve } from "./cpsat.mjs";
//   const response = await solve(
//     {
//       variables: [{ name: "x", domain: [0, 10] }],
//       objective: { vars: [0], coeffs: [-1] },
//     },
//     { max_time_in_seconds: 5 },
//     (line) => console.log(line),
//   );
//   response.status; // "OPTIMAL"
//   response.solution; // ["10"], strings because the values are 64 bit
//
// Model, parameters, and response are the JSON forms of CpModelProto,
// SatParameters, and CpSolverResponse with the field names of OR-Tools.
// The solver blocks while it runs, so call this from a web worker and terminate
// the worker to stop early. There is always just one solver thread.
import createCore from "./cpsat_core.mjs";

let core;

export async function solve(model, parameters = {}, onLog = undefined) {
  core ??= createCore();
  const module = await core.catch((error) => {
    core = undefined; // a failed download may be tried again
    throw error;
  });
  module.onLog = onLog;
  let text;
  try {
    text = module.ccall(
      "cpsat_solve",
      "string",
      ["string", "string"],
      [
        JSON.stringify(model),
        JSON.stringify({ ...parameters, log_search_progress: Boolean(onLog) }),
      ],
    );
  } catch (error) {
    core = undefined; // the memory of a crashed module is not usable
    throw error;
  }
  if (text.startsWith("!")) throw new Error(text.slice(1));
  return JSON.parse(text);
}
