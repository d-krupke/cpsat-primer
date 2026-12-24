// The items as text: typed, or taken from a file. Created in December 2026.
// `onChange(instance, message)` reports valid items.
import { createField } from "../instances/field.js";
import { formatItems, parseItems } from "../instances/items.js";

export function createItems(form, onChange) {
  const details = form.querySelector(".knapsack-items");
  const error = details.querySelector(".knapsack-error");
  const { text, open, file } = form.elements;
  let instance;

  function use(items, source) {
    const capacity = items.capacity ?? instance.capacity;
    const count = items.weights.length.toLocaleString("en-US");
    const kept =
      items.capacity === undefined
        ? ` It does not contain a capacity, so that stays ${capacity.toLocaleString(
            "en-US",
          )}.`
        : "";
    const message = source && `Opened ${source} with ${count} items.${kept}`;
    onChange({ ...items, capacity }, message);
  }

  const parts = { text, open, file, details, error };
  const field = createField(form, parts, {
    read: parseItems,
    use,
    otherwise:
      "Until this is fixed, the chart and the code keep the previous items.",
    /** Not while solving, or if the code has no place for the items. */
    canOpen: () =>
      !open.matches(":disabled") && !form.classList.contains("paused"),
  });
  return {
    showInstance(newInstance) {
      instance = newInstance;
      const isSame = describes(text.value, instance);
      field.show(isSame ? text.value : formatItems(instance));
    },
  };
}

/** Then the text stays as it is, with its own columns and remarks. */
function describes(text, instance) {
  try {
    const items = parseItems(text);
    items.capacity ??= instance.capacity;
    return formatItems(items) === formatItems(instance);
  } catch {
    return false;
  }
}
