// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel, CpSolver, Domain, weightedSum } from "cpsat";

const rectangles = [
  { width: 2, height: 3, value: 1 },
  { width: 4, height: 5, value: 1 },
];
const container = { width: 10, height: 10 };

const model = new CpModel();

// Create variables for the bottom-left and top-right corners of the rectangles
const corners = (upper, name) =>
  rectangles.map((_, i) => model.newIntVar(0, upper, `${name}_${i}`));
const left = corners(container.width, "x1");
const bottom = corners(container.height, "y1");
const right = corners(container.width, "x2");
const top = corners(container.height, "y2");

// Create variables to indicate if a rectangle is rotated
const rotated = rectangles.map((_, i) => model.newBoolVar(`rotated_${i}`));

// Create variables for the width and height, adjusted for rotation
const widths = [];
const heights = [];
rectangles.forEach(({ width, height }, i) => {
  const domain = Domain.fromValues([width, height]);
  widths.push(model.newIntVarFromDomain(domain, `width_${i}`));
  heights.push(model.newIntVarFromDomain(domain, `height_${i}`));
  // There are two possible assignments for width and height
  model.addAllowedAssignments(
    [widths[i], heights[i], rotated[i]],
    [
      [width, height, 0],
      [height, width, 1],
    ],
  );
});

// Create variables indicating if a rectangle is packed
const packed = rectangles.map((_, i) => model.newBoolVar(`packed_${i}`));

// Create interval variables representing the width and height of the rectangles
const intervals = (starts, sizes, ends, name) =>
  rectangles.map((_, i) =>
    model.newOptionalIntervalVar(
      starts[i],
      sizes[i],
      ends[i],
      packed[i],
      `${name}_${i}`,
    ),
  );
const xIntervals = intervals(left, widths, right, "x_interval");
const yIntervals = intervals(bottom, heights, top, "y_interval");

// Ensure no two rectangles overlap
model.addNoOverlap2D(xIntervals, yIntervals);

// Maximize the number of packed rectangles
const values = rectangles.map(({ value }) => value);
model.maximize(weightedSum(packed, values));

// Solve the model and print where the rectangles are
const solver = new CpSolver();
solver.parameters.logSearchProgress = true; // show what CP-SAT is doing
await solver.solve(model);
rectangles.forEach((_, i) => {
  if (!solver.value(packed[i])) return console.log(`${i} is not packed`);
  const corner = `(${solver.value(left[i])}, ${solver.value(bottom[i])})`;
  const size = `${solver.value(widths[i])} x ${solver.value(heights[i])}`;
  console.log(`${i} is at ${corner} with size ${size}`);
});
