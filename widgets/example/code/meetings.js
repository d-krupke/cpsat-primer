// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, Domain } from "cpsat";

// Convert time to index and back
const toIndex = (hour, minute) => (hour - 8) * 12 + minute / 5;
const toTime = (index) => {
  const minute = String((index % 12) * 5).padStart(2, "0");
  return `${8 + Math.floor(index / 12)}:${minute}`;
};

// Meeting definitions
const meetings = [
  {
    name: "meeting_a",
    startTimes: [
      [toIndex(8, 0), toIndex(12, 0)],
      [toIndex(16, 0), toIndex(17, 0)],
    ],
    duration: 120 / 5, // 2 hours
  },
  {
    name: "meeting_b",
    startTimes: [[toIndex(10, 0), toIndex(12, 0)]],
    duration: 30 / 5, // 30 minutes
  },
  {
    name: "meeting_c",
    startTimes: [[toIndex(16, 0), toIndex(17, 0)]],
    duration: 15 / 5, // 15 minutes
  },
  {
    name: "meeting_d",
    startTimes: [
      [toIndex(8, 0), toIndex(10, 0)],
      [toIndex(12, 0), toIndex(14, 0)],
    ],
    duration: 60 / 5, // 1 hour
  },
];

// Create a new CP-SAT model
const model = new CpModel();

// Create start time variables for each meeting
const starts = meetings.map(({ name, startTimes }) =>
  model.newIntVarFromDomain(Domain.fromIntervals(startTimes), `start_${name}`),
);

// Create interval variables for each meeting
const intervals = meetings.map(({ name, duration }, i) =>
  model.newFixedSizeIntervalVar(starts[i], duration, `interval_${name}`),
);

// Ensure that no two meetings overlap
model.addNoOverlap(intervals);

// Solve the model
const solver = new CpSolver();
await solver.solve(model);

// Extract and print the solution
if (solver.hasSolution())
  meetings.forEach(({ name }, i) =>
    console.log(`${name} starts at ${toTime(solver.value(starts[i]))}`),
  );
else console.log("No feasible solution found.");
