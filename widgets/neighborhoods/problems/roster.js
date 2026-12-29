// Who works when, for two weeks. Created in December 2026.
import { integer, isIndex, isListOf, range, total } from "../geometry.js";
import { formatRoster, readRoster, SHIFT_NAMES } from "./roster-text.js";

const NAMES = "Ada Ben Cleo Dan Eva Finn Gina Hugo Ida Jon".split(" ");
const WEEK = "Mon Tue Wed Thu Fri Sat Sun".split(" ");
const DAYS = 14;
const SHIFTS = ["", "E", "L", "N"];
const SHADES = ["", "--c1", "--c0", "--c2"];
const [LEFT, TOP] = [90, 34];
/** How large the cells are, where one is, and what comes below all of them. */
function layout({ plan, demand }) {
  const wide = demand.length > DAYS ? 896 / demand.length : 64;
  const high = plan.length > 14 ? 26 : 36;
  const cell = (p, d) => [LEFT + (d + 0.5) * wide, TOP + (p + 0.5) * high];
  return { wide, high, cell, below: TOP + plan.length * high + 12 };
}
/** The least and most working days if everybody works about the same. */
function fairOf({ plan, demand }) {
  const share = total(demand, (day) => total(day)) / plan.length;
  return [Math.floor(share), Math.ceil(share)].map((n) =>
    Math.min(n, demand.length),
  );
}
const isAllowed = (yesterday, today) => !today || today >= yesterday;

const staff = (plan, d, s) => total(plan, (row) => (row[d] === s ? 1 : 0));
const work = (row) => row.filter(Boolean).length;
const unfair = (row, [least, most]) =>
  Math.max(0, least - work(row), work(row) - most);
const allUnfair = (state) => {
  const fair = fairOf(state);
  return total(state.plan, (row) => unfair(row, fair));
};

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
  view(state) {
    const { wide, below } = layout(state);
    return [LEFT + state.demand.length * wide + 10, below + 3 * 24 + 6];
  },
  size: { min: 2, max: 7, value: 4 },
  most: 80,

  create(random) {
    const days = range(DAYS).map((d) => WEEK[d % 7]);
    const demand = days.map((_, d) =>
      d % 7 < 5 ? [0, 3, 2, 1] : [0, 2, 1, 1],
    );
    const state = this.start({ names: NAMES, days, demand }, random);
    const wishes = NAMES.flatMap((_, p) =>
      range(DAYS)
        .filter(() => random() < 0.2)
        .map((d) => [p, d]),
    );
    return { ...state, wishes };
  },

  hint: `One person per line, with an <code>x</code> for every wish for a free day. The
    first line has the days, and the last three lines tell how many people are
    needed.`,
  format: formatRoster,
  read: (text) => ({ instance: readRoster(text), notes: [] }),
  /** Random shifts that respect the rests. */
  start(instance, random) {
    const plan = instance.names.map(() => {
      const row = [];
      for (let d = 0; d < instance.days.length; d++) {
        const isTired = d >= 5 && row.slice(-5).every(Boolean);
        const shift = random() < 0.4 || isTired ? 0 : integer(random, 1, 3);
        row.push(isAllowed(row[d - 1] ?? 0, shift) ? shift : 0);
      }
      return row;
    });
    return { ...instance, plan };
  },

  items(state) {
    const { cell } = layout(state);
    return state.plan.flatMap((row, p) =>
      row.map((_, d) => ({ id: `${p}-${d}`, at: cell(p, d) })),
    );
  },

  pick(state, [x, y], size) {
    const { plan, demand } = state;
    const { wide, high, below } = layout(state);
    const count = demand.length;
    const people = Math.min(plan.length, size);
    const clamp = (value, most) => Math.max(0, Math.min(most, value));
    let rows = [
      clamp(Math.round((y - TOP) / high - people / 2), plan.length - people),
      people,
    ];
    let days = [
      clamp(Math.round((x - LEFT) / wide - size / 2), count - size),
      size,
    ];
    if (x < LEFT) {
      rows = [clamp(Math.floor((y - TOP) / high), plan.length - 1), 1];
      days = [0, count];
    } else if (y < TOP || y > below - 12) {
      rows = [0, plan.length];
      days = [clamp(Math.floor((x - LEFT) / wide), count - 1), 1];
    }
    return range(rows[1]).flatMap((p) =>
      range(days[1]).map((d) => `${rows[0] + p}-${days[0] + d}`),
    );
  },

  answer:
    "a shift from 0 to 3 for every person and day that respects the rests",
  isValid: ({ names, days }, plan) =>
    isListOf(plan, names.length, (row) =>
      isListOf(
        row,
        days.length,
        (shift, d) =>
          isIndex(shift, SHIFTS.length) &&
          isAllowed(row[d - 1] ?? 0, shift) &&
          (d < 5 || !row.slice(d - 5, d + 1).every(Boolean)),
      ),
    ),

  cost: (state) => 10 * gaps(state) + 5 * broken(state) + 3 * allUnfair(state),

  numbers: (state) => ({
    "Wrong staffing": gaps(state),
    "Broken wishes": broken(state),
    "Too many or few days": allUnfair(state),
  }),

  pieces(state) {
    const { names, days, plan, demand, wishes } = state;
    const { wide, high, cell, below } = layout(state);
    const fair = fairOf(state);
    const isNarrow = wide < 50;
    const short = (word, most) =>
      word.length > most ? `${word.slice(0, most - 1)}…` : word;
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
      text(`name-${p}`, 14, cell(p, 0)[1], short(names[p], 7), "left");
      text(
        `work-${p}`,
        LEFT - 16,
        cell(p, 0)[1],
        work(row),
        unfair(row, fair) ? "wrong" : "quiet",
      );
      row.forEach((shift, d) => {
        const at = cell(p, d);
        const [x, y] = at;
        const box = {
          x: x - wide / 2 + 2,
          y: y - high / 2 + 2,
          width: wide - 4,
          height: high - 4,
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
        cx: x + (isNarrow ? wide / 2 - 8 : 20),
        cy: y - 7,
        r: isNarrow ? 4 : 5,
        class: plan[p][d] ? "wish wrong" : "wish",
      };
      pieces.push({ key: `wish-${p}-${d}`, tag: "circle", attrs, z: 2 });
    }
    demand.forEach((day, d) => {
      const [x] = cell(0, d);
      text(`day-${d}`, x, 17, short(days[d], isNarrow ? 4 : 7), "quiet");
      for (const s of [1, 2, 3]) {
        const there = staff(plan, d, s);
        const isWrong = there !== day[s];
        text(
          `staff-${d}-${s}`,
          x,
          below + 24 * s - 12,
          isNarrow ? `${there}/${day[s]}` : `${there} / ${day[s]}`,
          isWrong ? "wrong" : "quiet",
        );
      }
    });
    SHIFT_NAMES.forEach((name, i) =>
      text(`shift-${name}`, 14, below + 24 * i + 12, name, "left quiet"),
    );
    return pieces;
  },

  data(state, free) {
    const { plan, demand, wishes } = state;
    return { plan, demand, wishes, free, fair: fairOf(state) };
  },
  apply: (state, plan) => ({ ...state, plan }),
};
