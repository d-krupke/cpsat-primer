// The items as text: typed, or taken from a file. Created in December 2026.
// `onChange(instance, message)` reports valid items; others stay in the text
// field with an explanation, so that they can be corrected there.
import { formatItems, parseItems } from "./csv.js";

const MAX_BYTES = 1_000_000; // far more than the allowed items need

export function createItems(form, onChange) {
  const details = form.querySelector(".knapsack-items");
  const error = details.querySelector(".knapsack-error");
  const { text, open, file } = form.elements;
  let instance;

  /** Read the text field; `source` is the name of the file it is from. */
  function read(source) {
    let items;
    try {
      items = parseItems(text.value);
    } catch (problem) {
      return refuse(problem.message, source);
    }
    accept();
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

  function accept() {
    error.textContent = "";
    text.removeAttribute("aria-invalid");
  }

  function refuse(message, source) {
    const start = source ? `Could not use ${source}. ` : "";
    error.textContent = `${start}${message} Until this is fixed, the chart and the code keep the previous items.`;
    text.setAttribute("aria-invalid", "true");
    details.open = true;
    if (source) details.scrollIntoView({ block: "nearest" });
  }

  async function load(source) {
    if (!source) return;
    if (source.size > MAX_BYTES)
      return refuse("The file is larger than 1 MB.", source.name);
    let content;
    try {
      content = await source.text();
    } catch {
      return refuse("The file cannot be read.", source.name); // e.g. a folder
    }
    // Spreadsheets and other binary files. UTF-16 also looks like this.
    if (/[\0\uFFFD]/.test(content))
      return refuse(
        "This is not a plain text file. In a spreadsheet, save it as CSV (UTF-8).",
        source.name,
      );
    if (!canOpen()) return; // solving or paused in the meantime
    text.value = content;
    read(source.name);
  }

  /** Not while solving, or if the code has no place for the items. */
  const canOpen = () =>
    !open.matches(":disabled") && !form.classList.contains("paused");

  text.addEventListener("input", () => read());
  details.addEventListener("toggle", () => {
    if (!details.open && error.textContent) details.open = true;
  });
  open.addEventListener("click", () => file.click());
  file.addEventListener("change", () => {
    load(file.files[0]);
    file.value = ""; // so that the same file can be opened again
  });

  // Files can be dropped anywhere on the example.
  const hasFile = (event) => event.dataTransfer?.types.includes("Files");
  const highlight = (on) => form.classList.toggle("dropping", on);
  form.addEventListener("dragover", (event) => {
    if (!hasFile(event)) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = canOpen() ? "copy" : "none";
    highlight(canOpen());
  });
  form.addEventListener("dragleave", (event) => {
    if (!form.contains(event.relatedTarget)) highlight(false);
  });
  form.addEventListener("drop", (event) => {
    if (!hasFile(event)) return;
    event.preventDefault(); // the browser would leave the page and show it
    highlight(false);
    if (canOpen()) load(event.dataTransfer.files[0]);
  });

  return {
    showInstance(newInstance) {
      instance = newInstance;
      if (!describes(text.value, instance)) text.value = formatItems(instance);
      accept();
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
