// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel } from "cpsat";

const model = new CpModel();
const employees = [1, 2, 3, 4].map((i) => model.newBoolVar(`x_employee_${i}`));

// Define the allowed assignments
const allowedAssignments = [
  [1, 0, 1, 0],
  [0, 1, 1, 0],
  [1, 0, 0, 1],
  [0, 1, 0, 1],
];

model.addAllowedAssignments(employees, allowedAssignments);
