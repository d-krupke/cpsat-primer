// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel } from "cpsat";

const model = new CpModel();
const varArray = ["x", "y", "z"].map((name) =>
  model.newIntVar(-100, 100, name),
);

// Create a variable for the index and a variable for the value at that index.
const index = model.newIntVar(0, varArray.length - 1, "index");
const valueAtIndex = model.newIntVar(-100, 100, "value_at_index");

// Apply the element constraint to link the index and value variables.
model.addElement(index, varArray, valueAtIndex);
