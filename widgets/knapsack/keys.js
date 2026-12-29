// Using the chart with the keyboard, created in December 2026: left and right
// go through the items by weight, up and down by value; space or enter packs.
const KEYS = {
  ArrowRight: ["weights", 1],
  ArrowLeft: ["weights", -1],
  ArrowUp: ["values", 1],
  ArrowDown: ["values", -1],
};

export function enableKeys(svg, { items, current, point, onToggle }) {
  svg.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.altKey || event.metaKey) return;
    const pointed = current();
    if (event.key in KEYS) {
      const [name, step] = KEYS[event.key];
      point(neighbor(items()[name], pointed, step));
    } else if (event.key === " " || event.key === "Enter") {
      if (pointed !== undefined) {
        onToggle(pointed);
        point(pointed);
      }
    } else return;
    event.preventDefault(); // scrolling
  });
  svg.addEventListener("blur", () => point(undefined));
}

/** The item with the next larger or smaller number, or the first one. */
export function neighbor(numbers, item, step) {
  const order = numbers.map((_, i) => i);
  order.sort((a, b) => numbers[a] - numbers[b] || a - b);
  if (item === undefined) return step > 0 ? order[0] : order.at(-1);
  return order[order.indexOf(item) + step] ?? item;
}
