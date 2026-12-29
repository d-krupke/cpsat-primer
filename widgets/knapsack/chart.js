// The part of the example below the code, created in December 2026: dots,
// platypus, and the items as text.
//
// `onChange(instance)` reports changed items and `onSolve()` asks for a solution;
// packing by hand stays in here.
import { animateCoins } from "./coins.js";
import { randomInstance, totals } from "./instance.js";
import { createItems } from "./items.js";
import { createPlot } from "./plot.js";
import { format } from "./view.js";

export function createChart(form, { onChange, onSolve }) {
  const find = (selector) => form.querySelector(selector);
  const { size, capacity, random, empty, swap } = form.elements;
  const status = find(".knapsack-status");
  let instance;
  let packing = new Set();
  let best; // the optimal value, once CP-SAT has found it for these items
  let note = ""; // what else there is to say about the last solve
  let busy = false;
  let solved = false; // whether the packing is CP-SAT's
  let own; // the last packing by hand
  let answer; // CP-SAT's packing with its `note`, to compare both

  const plot = createPlot(find("svg"), {
    onToggle: toggle,
    onPoint: describe,
    onMove: move,
    isLocked: () => busy,
  });
  const items = createItems(form, (changed, message) => {
    onChange(changed);
    if (message) status.textContent = message;
  });

  function show(newPacking, animate = true) {
    const added = [...newPacking].filter((i) => !packing.has(i)).length;
    const removed = packing.size + added - newPacking.size;
    packing = newPacking;
    if (animate && added + removed)
      animateCoins(
        find(".knapsack-coins"),
        added || removed,
        added ? "in" : "out",
      );
    plot.showPacking(packing);
    const { weight, value } = totals(instance, packing);
    const excess = weight - instance.capacity;
    const filled = instance.capacity ? weight / instance.capacity : excess > 0;
    find(".knapsack-bar div").style.width = `${Math.min(1, filled) * 100}%`;
    form.classList.toggle("too-heavy", excess > 0);
    const parts = [
      `<strong>Value ${format(value)}</strong>`,
      `<span>Weight ${format(weight)} of ${format(instance.capacity)}</span>`,
      `<span>${packing.size} ${
        packing.size === 1 ? "item" : "items"
      } packed</span>`,
    ];
    find(".knapsack-totals").innerHTML = parts.join(" ");
    status.textContent = verdict(value, excess);
    showSwap();
  }

  function showSwap() {
    swap.textContent = solved ? "Back to my packing" : "Show CP-SAT's packing";
    if (!answer) swap.textContent = "Back to my packing";
    swap.disabled = busy || !(solved ? own?.size : answer);
  }

  /** What the reader has packed without CP-SAT. */
  function showOwn(newPacking) {
    solved = false;
    own = newPacking;
    show(own);
  }

  function verdict(value, excess) {
    if (excess > 0)
      return `Too heavy by ${format(excess)}. Take something out again.`;
    if (best === undefined || value >= best) return note;
    const missing = format(best - value);
    return `This is ${missing} below the best possible value of ${format(
      best,
    )}.`;
  }

  function toggle(item) {
    if (busy) return;
    const changed = new Set(packing);
    if (!changed.delete(item)) changed.add(item);
    if (best === undefined) note = "";
    showOwn(changed);
  }

  /** A solution is kept up to date, but a packing by hand is the reader's. */
  function move(item, weight, value) {
    const again = solved;
    const weights = instance.weights.with(item, weight);
    const values = instance.values.with(item, value);
    onChange({ ...instance, weights, values });
    if (again && form.checkValidity()) onSolve();
  }

  /** `moved` are the numbers of a dot that is just being moved. */
  function describe(item, moved) {
    if (item === undefined) {
      find(".knapsack-item").textContent = "";
      return;
    }
    const weight = format(moved?.weight ?? instance.weights[item]);
    const value = format(moved?.value ?? instance.values[item]);
    const packed = packing.has(item) ? ", packed" : "";
    find(".knapsack-item").textContent =
      `Item ${item}: weight ${weight}, value ${value}${packed}`;
  }

  /** After Enter, leaving the field reports the same number once more. */
  function onNumber(field, current, use) {
    const apply = () => {
      if (field.valueAsNumber !== current() && field.reportValidity())
        use(field.valueAsNumber);
    };
    field.addEventListener("change", apply);
    field.addEventListener("keydown", (event) => {
      if (event.key !== "Enter") return;
      event.preventDefault();
      apply();
    });
  }
  onNumber(
    size,
    () => instance.weights.length,
    (count) => onChange(randomInstance(count)),
  );
  onNumber(
    capacity,
    () => instance.capacity,
    (number) => onChange({ ...instance, capacity: number }),
  );
  random.addEventListener("click", () =>
    onChange(randomInstance(instance.weights.length)),
  );
  empty.addEventListener("click", () => showOwn(new Set()));
  swap.addEventListener("click", () => {
    if (solved) return showOwn(own);
    solved = true;
    note = answer.note;
    show(answer.packing);
  });

  return {
    /** Show other items, or pause the chart if there are none to show. */
    set instance(changed) {
      form.classList.toggle("paused", !changed);
      best = undefined;
      answer = undefined;
      solved = false;
      note = "";
      if (!changed) return;
      const same = (name) => String(instance?.[name]) === String(changed[name]);
      const sameItems = same("weights") && same("values");
      const sameSize = instance?.weights.length === changed.weights.length;
      const edited = sameSize && countChanges(instance, changed) === 1;
      instance = changed;
      size.value = instance.weights.length;
      capacity.value = instance.capacity;
      if (!sameItems) {
        describe();
        plot.showInstance(instance);
      }
      items.showInstance(instance);
      // A packing only makes sense for (nearly) the same items.
      const isKept = sameItems || edited;
      if (!isKept) own = undefined;
      show(isKept ? packing : new Set(), false);
    },
    /** `optimum` is only known if the model is the original one. */
    showSolution(solution, message, optimum = false) {
      const chosen = solution.flatMap((value, i) => (value ? [i] : []));
      note = message;
      const packed = new Set(chosen);
      best = optimum ? totals(instance, packed).value : undefined;
      answer = { packing: packed, note };
      solved = true;
      show(packed);
    },
    set message(text) {
      note = "";
      status.textContent = text;
    },
    set busy(value) {
      busy = value;
      for (const fieldset of form.querySelectorAll("fieldset"))
        fieldset.disabled = value;
      empty.disabled = value;
      showSwap();
    },
  };
}

/** The number of items that differ. */
const countChanges = (before, after) =>
  after.weights.filter(
    (weight, i) =>
      weight !== before.weights[i] || after.values[i] !== before.values[i],
  ).length;
