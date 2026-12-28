// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, Domain } from "cpsat";

const toIndex = (hour, minute) => (hour - 8) * 12 + minute / 5;
const toTime = (index) => {
  const minute = String((index % 12) * 5).padStart(2, "0");
  return `${8 + Math.floor(index / 12)}:${minute}`;
};
const between = (from, to) => [toIndex(from, 0), toIndex(to, 0)];

// Meeting definitions
const meetings = [
  {
    name: "meeting_a",
    startTimes: [between(8, 12), between(16, 16)],
    duration: 24,
  },
  { name: "meeting_b", startTimes: [between(10, 12)], duration: 48 },
  { name: "meeting_c", startTimes: [between(16, 17)], duration: 6 },
  {
    name: "meeting_d",
    startTimes: [between(8, 10), between(12, 14)],
    duration: 12,
  },
  { name: "meeting_e", startTimes: [between(10, 12)], duration: 24 },
  { name: "meeting_f", startTimes: [between(14, 14)], duration: 48 },
  { name: "meeting_g", startTimes: [between(14, 16)], duration: 24 },
];
const rooms = ["room_a", "room_b"];

// Create the model
const model = new CpModel();

// Create start time and room variables
const starts = meetings.map(({ name, startTimes }) =>
  model.newIntVarFromDomain(Domain.fromIntervals(startTimes), `start_${name}`),
);
const inRoom = meetings.map(({ name }) =>
  rooms.map((room) => model.newBoolVar(`${name}_in_${room}`)),
);

// We need a separate interval for each room
const intervals = meetings.map(({ name, duration }, i) =>
  rooms.map((room, r) =>
    model.newOptionalFixedSizeIntervalVar(
      starts[i],
      duration,
      inRoom[i][r],
      `interval_${name}_in_${room}`,
    ),
  ),
);

// Ensure each meeting is assigned to exactly one room
for (const options of inRoom) model.addExactlyOne(options);

for (const r of rooms.keys())
  model.addNoOverlap(intervals.map((ofMeeting) => ofMeeting[r]));

// Solve the model and print the solution
const solver = new CpSolver();
await solver.solve(model);
if (solver.hasSolution())
  meetings.forEach(({ name }, i) => {
    const room = rooms.find((_, r) => solver.value(inRoom[i][r]));
    const time = toTime(solver.value(starts[i]));
    console.log(`${name} starts at ${time} in ${room}`);
  });
else console.log("No feasible solution found.");
