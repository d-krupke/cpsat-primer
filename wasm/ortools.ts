// What the primer uses of or-tools-wasm by Axel Wickman, created in December 2026.
// The Dockerfile bundles it with that package's sources into `ortools.js`.
//
//   import { CpModel, solve } from "./ortools.js";
//   const model = new CpModel();
//   model.maximize(model.newIntVar(0, 10, "x"));
//   const response = await solve(model.modelProto, { maxTimeInSeconds: 5 }, {
//     onLog: (line) => console.log(line),
//   });
//   response.status; // "OPTIMAL"
//   response.solution; // [10n]
//
// The modelling classes are those of the package. `solve` is a small addition for
// pages with a single thread: there, the package's own `solve` reports the progress
// after the search, because the solver blocks its thread meanwhile. This one calls
// `onLog(line, stop)`, `onSolution(response, stop)`, and `onBound(bound, stop)`
// during the search; calling `stop()` in them ends it with the best solution so
// far. They must not be async. Call it from a web worker, and terminate the worker
// to stop from outside.
import { DirectCpSatExecutor } from "../lib/cp_sat/direct_executor.js";
import type { CpSatOperation } from "../lib/cp_sat/protocol.js";
import type { CpModelProto, CpSolverResponse } from "../lib/generated/cp_model.js";
import { descriptorSet } from "../lib/generated/cp_sat_descriptors.js";
import type { SatParameters } from "../lib/generated/sat_parameters.js";
import { decodeNative, encodeNative, nativeSchema } from "../lib/native_proto.js";
import { createRuntimeLoader } from "../lib/runtime_loader_core.js";

export * from "../lib/cp_sat/high_level_api.js";

type Stop = () => void;
type Events = {
  onLog?: (line: string, stop: Stop) => void;
  onSolution?: (response: CpSolverResponse, stop: Stop) => void;
  onBound?: (bound: number, stop: Stop) => void;
};

const file = (name: string) => new URL(name, import.meta.url).href;
const loader = createRuntimeLoader({
  loadFactory: async (url) => (await import(url)).default,
});
/** Browsers without JSPI, such as Firefox and Safari, need the larger module. */
const load = async () => {
  try {
    return await loader.loadRuntime("cp_sat_runtime", (flavor) => {
      const suffix = flavor === "jspi" ? "" : "_asyncify";
      return { jsUrl: file(`cp_sat_runtime${suffix}.js`), locateFile: file };
    });
  } catch (cause) {
    throw new Error(
      "CP-SAT could not be loaded. Check your connection and try again.",
      { cause },
    );
  }
};
const executor = new DirectCpSatExecutor(load);

const schema = nativeSchema(descriptorSet);
const type = (name: string) => schema(`operations_research.sat.${name}`);
const encode = (name: string, value: object) => encodeNative(type(name), value);
const decode = (bytes: Uint8Array) =>
  decodeNative<CpSolverResponse>(type("CpSolverResponse"), bytes);

/** Fields may be written as in OR-Tools or in camel case. */
export async function solve(
  model: CpModelProto,
  parameters: SatParameters = {},
  { onLog, onSolution, onBound }: Events = {},
): Promise<CpSolverResponse & { statistics?: string }> {
  const module = await load();
  const stopFlag = module.ccall("cp_sat_interrupt_address", "number", [], []);
  const stop = () => void Atomics.store(module.HEAPU8, stopFlag as number, 1);
  let failure: { error: unknown } | undefined;
  const operation: CpSatOperation = {
    type: "solve",
    model: encode("CpModelProto", model),
    parameters: encode("SatParameters", {
      ...singleThread(model, parameters),
      logToStdout: false,
      logSearchProgress: Boolean(onLog),
    }),
    callbacks: {
      log: Boolean(onLog),
      solution: Boolean(onSolution),
      bestBound: Boolean(onBound),
    },
  };
  const onEvent = (event: any) => {
    if (failure) return;
    try {
      if (event.type === "log") onLog?.(event.message, stop);
      if (event.type === "bestBound") onBound?.(event.bound, stop);
      if (event.type === "solution") onSolution?.(decode(event.response), stop);
    } catch (error) {
      failure = { error }; // the solver has to finish before this may leave
      stop();
    }
  };
  const result = await executor.execute(operation, { onEvent }).result;
  if (failure) throw failure.error;
  if (result.type !== "solve") throw new Error("Unexpected answer.");
  const response = decode(result.response);
  if (response.status === "MODEL_INVALID")
    throw new Error(`Model: ${(await validate(model)) || response.solutionInfo}`);
  return { ...response, statistics: result.statistics };
}

/**
 * Other builds run several strategies at the same time. With one thread, they take
 * turns instead; a batch size of 1 keeps the solver from creating threads for them.
 * Two features only work with a single strategy.
 */
function singleThread(model: any, parameters: any): SatParameters {
  const isSingle =
    parameters.enumerateAllSolutions ||
    parameters.enumerate_all_solutions ||
    model.assumptions?.length;
  const isChosen = "interleaveSearch" in parameters || "interleave_search" in parameters;
  return {
    ...parameters,
    ...(isChosen && !isSingle ? {} : { interleaveSearch: !isSingle }),
    interleaveBatchSize: 1,
    numWorkers: 1,
  };
}

/** What is wrong with a model, or an empty text. */
export async function validate(model: CpModelProto): Promise<string> {
  const operation = { type: "validate", model: encode("CpModelProto", model) } as const;
  const result = await executor.execute(operation, { onEvent() {} }).result;
  return result.type === "validate" ? result.message : "";
}

/** OR-Tools' summary of a model. */
export async function describeModel(model: CpModelProto): Promise<string> {
  const operation = { type: "modelStats", input: encode("CpModelProto", model) } as const;
  const result = await executor.execute(operation, { onEvent() {} }).result;
  return result.type === "statistics" ? result.report : "";
}
