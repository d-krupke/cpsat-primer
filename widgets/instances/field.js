// Lets readers bring their own data: as text, or from a file that they open or drop.
// Created in December 2026.
//
//   const field = createField(root, { text, open, file, details, error }, {
//     read(text) {},              // throws an error that explains what is wrong
//     use(data, source) {},       // `source` is the name of the file, if there is one
//     otherwise: "Until this is fixed, …",
//   });
//   field.show("weight,value\n1,2");   // after a change somewhere else
//
// Wrong data stays in the text field with an explanation, so that it can be
// corrected there. `fieldView` and `createFieldIn` are for widgets without own
// elements for this.
import { loadStyle } from "../cpsat/style.js";

const MAX_BYTES = 1_000_000; // far more than any example can solve

export const fieldView = (label, format) => `
  <details class="instance"><summary>Use your own data</summary>
    <p>${format} You can also drop a file anywhere on this example. Nothing leaves
      your browser.</p>
    <p class="instance-error" role="alert"></p>
    <textarea rows="10" spellcheck="false" autocapitalize="off" autocomplete="off"
      aria-label="${label}"></textarea>
    <button type="button">Open a file</button>
    <input type="file" aria-label="File" hidden>
  </details>`;

/** For a root that contains `fieldView`. */
export function createFieldIn(root, options) {
  loadStyle(new URL("field.css", import.meta.url));
  const details = root.querySelector(".instance");
  const parts = {
    text: details.querySelector("textarea"),
    open: details.querySelector("button"),
    file: details.querySelector("input"),
    details,
    error: details.querySelector(".instance-error"),
  };
  return createField(root, parts, options);
}

export function createField(root, parts, options) {
  const { text, open, file, details, error } = parts;
  const { read, use, otherwise, canOpen = () => true } = options;

  function apply(source) {
    let data;
    try {
      data = read(text.value);
    } catch (problem) {
      return refuse(problem.message, source);
    }
    accept();
    use(data, source);
  }

  function accept() {
    error.textContent = "";
    text.removeAttribute("aria-invalid");
  }

  function refuse(message, source) {
    const start = source ? `Could not use ${source}. ` : "";
    error.textContent = `${start}${message} ${otherwise}`;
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
    if (!canOpen()) return; // something has changed in the meantime
    text.value = content;
    apply(source.name);
  }

  text.addEventListener("input", () => apply());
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
  const highlight = (on) => root.classList.toggle("dropping", on);
  root.addEventListener("dragover", (event) => {
    if (!hasFile(event)) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = canOpen() ? "copy" : "none";
    highlight(canOpen());
  });
  root.addEventListener("dragleave", (event) => {
    if (!root.contains(event.relatedTarget)) highlight(false);
  });
  root.addEventListener("drop", (event) => {
    if (!hasFile(event)) return;
    event.preventDefault(); // the browser would leave the page and show it
    highlight(false);
    if (canOpen()) load(event.dataTransfer.files[0]);
  });

  return {
    show(content) {
      if (text.value !== content) text.value = content;
      accept();
    },
    /** Like opening a file with this content. */
    load(content, source) {
      text.value = content;
      apply(source);
    },
  };
}
