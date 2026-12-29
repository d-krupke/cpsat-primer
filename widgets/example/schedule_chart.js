// Who does what at which time, created in December 2026: one row per task with
// the times at which it may start and, as a bar, the time that it got.
import { shortNames } from "../cpsat/structure.js";
import { add } from "../cpsat/svg.js";

const ROW = 32;
const BAR = 18;
const TOP = 8;

/** `unit` is the time between two lines, `label(time)` the text below them. */
export function scheduleChart({ unit, label }) {
  return (svg, { schedules }, width) => {
    const tasks = tasksOf(schedules);
    const names = shortNames([...tasks.keys()]);
    const longest = Math.max(...names.map((name) => name.length));
    const left = Math.min(width * 0.35, 16 + 7.5 * longest);
    const right = width - 14;
    const bottom = TOP + ROW * names.length;
    const [begin, end] = rangeOf(schedules, unit);
    const x = (time) =>
      left + ((time - begin) / (end - begin)) * (right - left);

    const lines = Math.round((end - begin) / unit);
    const every = Math.ceil((lines * 44) / (right - left));
    for (let i = 0; i <= lines; i++) {
      const at = x(begin + i * unit);
      const line = { x1: at, x2: at, y1: TOP, y2: bottom, class: "grid" };
      add(svg, "line", line);
      const place = { x: at, y: bottom + 18, class: "time" };
      if (i % every === 0) add(svg, "text", place, label(begin + i * unit));
    }
    const said = [];
    [...tasks.values()].forEach((bars, row) => {
      const y = TOP + ROW * (row + 0.5);
      add(svg, "text", { x: left - 10, y, class: "task" }, names[row]);
      for (const { task, start, size, isPresent, machine } of bars) {
        if (!isPresent) continue;
        const bar = add(svg, "rect", {
          "data-key": names[row],
          class: `bar machine-${machine % 4}`,
          x: x(start),
          y: y - BAR / 2,
          width: Math.max(2, x(start + size) - x(start)),
          height: BAR,
          rx: 2,
        });
        const { name } = schedules[machine];
        const when = `${label(start)} to ${label(start + size)}`;
        const title = task.replace(/^start_/, "");
        bar.dataset.tip = [title, name, when].filter(Boolean).join("\n");
        said.push(`${names[row]}: ${when}${name && ` in ${name}`}`);
      }
      for (const [from, to] of bars[0].starts) {
        const [a, b] = [from, to].map((time) =>
          x(Math.min(end, Math.max(begin, time))),
        );
        add(svg, "line", { class: "possible", x1: a, x2: b, y1: y, y2: y });
        for (const cx of [a, b])
          add(svg, "circle", { class: "possible", cx, cy: y, r: 3 });
      }
    });
    svg.setAttribute("aria-label", `Schedule. ${said.join(", ")}.`);
    return bottom + 28;
  };
}

/** Intervals with the same start are options for one task. */
function tasksOf(schedules) {
  const tasks = new Map();
  schedules.forEach(({ bars }, machine) => {
    for (const bar of bars) {
      const options = tasks.get(bar.task) ?? [];
      tasks.set(bar.task, [...options, { ...bar, machine }]);
    }
  });
  return tasks;
}

function rangeOf(schedules, unit) {
  const present = schedules.flatMap(({ bars }) => bars);
  const used = present.filter(({ isPresent }) => isPresent);
  const last = Math.max(unit, ...used.map((bar) => bar.start + bar.size));
  const first = Math.min(...used.map((bar) => bar.start), last);
  // Usual bounds such as 0 to 100000 must not squeeze everything else.
  const times = present
    .flatMap(({ starts }) => starts.flat())
    .filter((time) => time <= 2 * last && time >= first - last);
  const begin = Math.floor(Math.min(first, ...times) / unit) * unit;
  return [begin, Math.ceil(Math.max(last, ...times) / unit) * unit];
}

/** HTML that explains the colors. */
export function scheduleCaption({ schedules }) {
  const start = '<span class="key possible"></span> possible start';
  const machines = schedules.map(
    ({ name }, i) =>
      `<span class="key machine-${i % 4}"></span> ${
        schedules.length > 1 ? escape(name || `Resource ${i}`) : "scheduled"
      }`,
  );
  return [...machines, start]
    .map((text) => `<span class="entry">${text}</span>`)
    .join(" ");
}

const escape = (text) => text.replace(/[&<>]/g, (c) => `&#${c.charCodeAt(0)};`);
