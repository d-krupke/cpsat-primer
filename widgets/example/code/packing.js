// "cpsat" uses or-tools-wasm, https://github.com/Axelwickm/or-tools-wasm
import { CpModel } from "cpsat";

const rectangles = [
  { width: 2, height: 3 },
  { width: 4, height: 5 },
];
const container = { width: 10, height: 10 };

const model = new CpModel();

// Create variables for the bottom-left corners of the rectangles
const xs = rectangles.map(({ width }, i) =>
  model.newIntVar(0, container.width - width, `x1_${i}`),
);
const ys = rectangles.map(({ height }, i) =>
  model.newIntVar(0, container.height - height, `y1_${i}`),
);

// Create interval variables representing the width and height of the rectangles
const xIntervals = rectangles.map(({ width }, i) =>
  model.newFixedSizeIntervalVar(xs[i], width, `x_interval_${i}`),
);
const yIntervals = rectangles.map(({ height }, i) =>
  model.newFixedSizeIntervalVar(ys[i], height, `y_interval_${i}`),
);

// Ensure no two rectangles overlap
model.addNoOverlap2D(xIntervals, yIntervals);
