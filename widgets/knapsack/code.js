// The editable JavaScript version of the example, created in December 2026.
// The code is the only place where the current items are stored: the chart
// reads them from there (`readInputs`) and writes changes back (`writeInputs`).
import { isValid } from "./instance.js";

const MODEL = `// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, weightedSum } from "cpsat";

// Specifying the input
const weights = [];
const values = [];
const capacity = 0;

// Now we solve the problem
const model = new CpModel();
const xs = weights.map((_, i) => model.newBoolVar(\`x_\${i}\`));

model.add(weightedSum(xs, weights).le(capacity));
model.maximize(weightedSum(xs, values));

const solver = new CpSolver();
solver.parameters.logSearchProgress = true; // show what CP-SAT is doing
await solver.solve(model);

console.log("Optimal selection:", xs.flatMap((x, i) => (solver.value(x) ? [i] : [])));
console.log("Total packed value:", solver.objectiveValue);
`;

const INPUT = /^(const (weights|values|capacity) = )(\[[\d,\s]*\]|\d+)(?=;)/gm;

/** The instance in the Python example, so that it is only written down once. */
export function readPython(python) {
  const read = (name) => {
    const match = python.match(new RegExp(`^${name} = ([\\d\\[\\], ]+)$`, "m"));
    if (!match) throw new Error(`The example does not define ${name}.`);
    return JSON.parse(match[1]);
  };
  return {
    weights: read("weights"),
    values: read("values"),
    capacity: read("capacity"),
  };
}

/** The instance in the code, or `undefined` if it is not simply written there. */
export function readInputs(code) {
  const inputs = {};
  for (const [, , name, literal] of code.matchAll(INPUT)) {
    if (name in inputs) return undefined;
    try {
      inputs[name] = JSON.parse(literal.replace(/,\s*\]$/, "]"));
    } catch {
      return undefined; // in the middle of typing
    }
  }
  const { weights, values, capacity } = inputs;
  const complete =
    Array.isArray(weights) &&
    Array.isArray(values) &&
    Number.isInteger(capacity);
  return complete && isValid(inputs) ? inputs : undefined;
}

export function writeInputs(code, instance) {
  return code.replace(INPUT, (_, start, name) => {
    const value = instance[name];
    return start + (Array.isArray(value) ? `[${value.join(", ")}]` : value);
  });
}

export const codeFor = (instance) => writeInputs(MODEL, instance);

/** Whether only the numbers differ, so that the result is known to be right. */
export function hasOriginalModel(code) {
  const blank = { weights: [], values: [], capacity: 0 };
  return writeInputs(code, blank) === MODEL;
}
