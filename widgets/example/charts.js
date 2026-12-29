// Which examples have a chart, created in December 2026.
//
// A chart shows the structure of the solved model, see
// `widgets/cpsat/structure.js`, so it follows what readers change in the code.
// `code/<name>.json` has the structure of the original code: the chart is there
// at once, without loading the solver. After changing an example, update it with
//
//   UPDATE_CHARTS=1 node --test widgets/example/
import { circuitCaption, drawCircuit, editCircuit } from "./circuit_chart.js";
import { writePacking } from "./packing_code.js";
import { PRESETS } from "./packing_instances.js";
import { createPackingView } from "./packing_view.js";
import { scheduleCaption, scheduleChart } from "./schedule_chart.js";

// The meetings count in steps of 5 minutes from 8:00 on.
const clock = (index) => {
  const minute = String((index % 12) * 5).padStart(2, "0");
  return `${8 + Math.floor(index / 12)}:${minute}`;
};
const meetings = {
  part: "schedules",
  draw: scheduleChart({ unit: 12, label: clock }),
  caption: scheduleCaption,
};

/**
 * `part` is the part of the structure that `draw` needs. With `edit`, readers can
 * change the code in the chart, see `chart_view.js`, and `hint` tells them how. `create` replaces
 * `createChartView` for charts with more to do, without a stored structure, and
 * `start` changes the code with which readers begin.
 */
export const CHARTS = {
  circuit: {
    part: "circuits",
    draw: drawCircuit,
    caption: circuitCaption,
    edit: editCircuit,
    hint: "Click a cost to change it in the code and solve again.",
  },
  meetings,
  meetings_with_rooms: meetings,
  packing_with_rotations: {
    create: createPackingView,
    // A puzzle invites to play, unlike the two rectangles in the text.
    start: (code) => writePacking(code, PRESETS.cut[1]),
  },
};
