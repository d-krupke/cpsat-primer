// Who works when, for two weeks. Created in December 2026.
import { integer, isIndex, isListOf, range, total } from "../geometry.js";

const NAMES = "Ada Ben Cleo Dan Eva Finn Gina Hugo Ida Jon".split(" ");
const DAYS = 14;
const SHIFTS = ["", "E", "L", "N"];
const SHADES = ["", "--c1", "--c0", "--c2"];
const [LEFT, TOP, WIDE, HIGH] = [90, 34, 64, 36];
const FAIR = [7, 8]; // working days
const below = TOP + NAMES.length * HIGH + 12;
const cell = (p, d) => [LEFT + d * WIDE + WIDE / 2, TOP + p * HIGH + HIGH / 2];
const isAllowed = (yesterday, today) => !today || today >= yesterday;

const staff = (plan, d, s) => total(plan, (row) => (row[d] === s ? 1 : 0));
const work = (row) => row.filter(Boolean).length;
const unfair = (row) => Math.max(0, FAIR[0] - work(row), work(row) - FAIR[1]);
const each = (count) => range(NAMES.length).flatMap(count);

function gaps({ plan, demand }) {
  return total(demand, (day, d = demand.indexOf(day)) =>
    total([1, 2, 3], (s) => Math.abs(day[s] - staff(plan, d, s))),
  );
}
const broken = ({ plan, wishes }) =>
  total(wishes, ([p, d]) => (plan[p][d] ? 1 : 0));

export default {
  title: "Shift roster",
  text: `Click to plan a few days of a few people again, or draw a box. A click on a
    name plans this person again, a click on a day everybody on that day. E, L,
    and N are early, late, and night shifts, rings are wishes for a free day, and
    the numbers below show whether enough people are there.`,
  task: `Only click on names until nothing improves anymore. Then free several people at once.`,
  width: LEFT + DAYS * WIDE + 10,
  height: below + 3 * 24 + 6,
  size: { min: 2, max: 7, value: 4 },
  most: 80,

  create(random) {
    const plan = NAMES.map(() => {
      const row = [];
      for (let d = 0; d < DAYS; d++) {
        const isTired = d >= 5 && row.slice(-5).every(Boolean);
        const shift = random() < 0.4 || isTired ? 0 : integer(random, 1, 3);
        row.push(isAllowed(row[d - 1] ?? 0, shift) ? shift : 0);
      }
      return row;
    });
    const demand = range(DAYS).map((d) =>
      d % 7 < 5 ? [0, 3, 2, 1] : [0, 2, 1, 1],
    );
    const wishes = each((p) =>
      range(DAYS)
        .filter(() => random() < 0.2)
        .map((d) => [p, d]),
    );
    return { plan, demand, wishes };
  },

  items: ({ plan }) =>
    plan.flatMap((row, p) =>
      row.map((_, d) => ({ id: `${p}-${d}`, at: cell(p, d) })),
    ),

  pick({ plan }, [x, y], size) {
    const people = Math.min(plan.length, size);
    const clamp = (value, high) => Math.max(0, Math.min(high, value));
    let rows = [
      clamp(Math.round((y - TOP) / HIGH - people / 2), plan.length - people),
      people,
    ];
    let days = [
      clamp(Math.round((x - LEFT) / WIDE - size / 2), DAYS - size),
      size,
    ];
    if (x < LEFT) {
      rows = [clamp(Math.floor((y - TOP) / HIGH), plan.length - 1), 1];
      days = [0, DAYS];
    } else if (y < TOP || y > below - 12) {
      rows = [0, plan.length];
      days = [clamp(Math.floor((x - LEFT) / WIDE), DAYS - 1), 1];
    }
    return range(rows[1]).flatMap((p) =>
      range(days[1]).map((d) => `${rows[0] + p}-${days[0] + d}`),
    );
  },

  answer:
    "a shift from 0 to 3 for every person and day that respects the rests",
  isValid: (_, plan) =>
    isListOf(plan, NAMES.length, (row) =>
      isListOf(
        row,
        DAYS,
        (shift, d) =>
          isIndex(shift, SHIFTS.length) &&
          isAllowed(row[d - 1] ?? 0, shift) &&
          (d < 5 || !row.slice(d - 5, d + 1).every(Boolean)),
      ),
    ),

  cost: (state) =>
    10 * gaps(state) + 5 * broken(state) + 3 * total(state.plan, unfair),

  numbers: (state) => ({
    "Wrong staffing": gaps(state),
    "Broken wishes": broken(state),
    "Too many or few days": total(state.plan, unfair),
  }),

  pieces({ plan, demand, wishes }) {
    const pieces = [];
    const text = (key, x, y, content, cls = "") =>
      pieces.push({
        key,
        tag: "text",
        attrs: { x, y, class: cls },
        text: content,
        z: 2,
      });
    plan.forEach((row, p) => {
      text(`name-${p}`, 14, cell(p, 0)[1], NAMES[p], "left");
      text(
        `work-${p}`,
        LEFT - 16,
        cell(p, 0)[1],
        work(row),
        unfair(row) ? "wrong" : "quiet",
      );
      row.forEach((shift, d) => {
        const at = cell(p, d);
        const [x, y] = at;
        const box = {
          x: x - WIDE / 2 + 2,
          y: y - HIGH / 2 + 2,
          width: WIDE - 4,
          height: HIGH - 4,
          rx: 4,
        };
        pieces.push({
          key: `cell-${p}-${d}-${shift}`,
          tag: "g",
          attrs: {
            class: shift ? "cell" : "cell off",
            style: `--shade: var(${SHADES[shift] || "--line"})`,
          },
          children: [
            { tag: "rect", attrs: box },
            { tag: "text", attrs: { x, y }, text: SHIFTS[shift] },
          ],
          items: [`${p}-${d}`],
          at,
        });
      });
    });
    for (const [p, d] of wishes) {
      const [x, y] = cell(p, d);
      const attrs = {
        cx: x + 20,
        cy: y - 7,
        r: 5,
        class: plan[p][d] ? "wish wrong" : "wish",
      };
      pieces.push({ key: `wish-${p}-${d}`, tag: "circle", attrs, z: 2 });
    }
    demand.forEach((day, d) => {
      const [x] = cell(0, d);
      text(
        `day-${d}`,
        x,
        17,
        "Mon Tue Wed Thu Fri Sat Sun".split(" ")[d % 7],
        "quiet",
      );
      for (const s of [1, 2, 3]) {
        const there = staff(plan, d, s);
        const isWrong = there !== day[s];
        text(
          `staff-${d}-${s}`,
          x,
          below + 24 * s - 12,
          `${there} / ${day[s]}`,
          isWrong ? "wrong" : "quiet",
        );
      }
    });
    ["Early", "Late", "Night"].forEach((name, i) =>
      text(`shift-${name}`, 14, below + 24 * i + 12, name, "left quiet"),
    );
    return pieces;
  },

  data: (state, free) => ({ ...state, free, fair: FAIR }),
  apply: (state, plan) => ({ ...state, plan }),
};
