// Code that readers can change and run, like a cell of a notebook. Created in
// December 2026 for all interactive examples:
//
//   const cell = await createCell(root, { original: code, hint: "Try this!" });
//
// `root` contains the Python code and perhaps its output as the website shows
// them. The cell takes their place, with a second tab for the JavaScript version
// `original`. While nobody has changed it, it also runs from the Python tab.
// Without Python code, there is only JavaScript.
//
// Optional functions tell an example what happens: `onChange(isOriginal)` after
// every change of the code, `onBusy(isBusy)`, `onMessage(text)` while loading and
// solving or if that fails, and `onSolved(solved)`, see `CodeRunner.run`.
// `canRun()` may refuse.
import { CodeRunner } from "./client.js";
import { createEditor } from "./editor.js";
import { duration, element } from "./html.js";
import { loadStyle } from "./style.js";

const HINTS = {
  python: "Runs on your device, using the JavaScript version of this code.",
  changed: `You have changed the JavaScript version, so Run continues there.
    Reset it to run the code above.`,
};
const TABS = `
  <div role="group" aria-label="Language of the example">
    <button type="button" name="python">Python</button>
    <button type="button" name="javascript">JavaScript, editable</button>
  </div>
  <button type="button" name="reset">Reset</button>`;
const CONSOLE = `
  <div class="cpsat-row">
    <button type="button" class="cpsat-run">Run</button>
    <span class="cpsat-progress" role="status"></span>
    <button type="button" name="expand" hidden>Show all</button>
  </div>
  <pre class="cpsat-output" tabindex="0" aria-label="Output"></pre>`;
const nothing = () => {};

export async function createCell(root, options) {
  const { original, hint: javascriptHint } = options;
  const { onChange = nothing, onBusy = nothing, onMessage = nothing } = options;
  const { onSolved = nothing, canRun = () => true } = options;
  const [editor] = await Promise.all([
    createEditor("Editable JavaScript", changed),
    loadStyle(new URL("cell.css", import.meta.url)),
  ]);
  const [python, printed] = root.querySelectorAll(":scope > .listing");
  const tabs = element("div", "cpsat-tabs", TABS);
  const live = element("div", "cpsat-live");
  const hint = element("p", "cpsat-hint");
  const bar = element("div", "cpsat-console", CONSOLE);
  const cell = element("div", "cpsat-cell");
  live.append(editor.element);
  if (python) python.before(cell);
  else root.append(cell);
  const parts = [tabs, python, live, bar, printed, hint];
  cell.append(...parts.filter(Boolean));

  const button = (name) => cell.querySelector(`button[name=${name}]`);
  const runButton = bar.querySelector(".cpsat-run");
  const output = bar.querySelector(".cpsat-output");
  const progress = bar.querySelector(".cpsat-progress");
  const runner = new CodeRunner();
  let isBusy = false;
  let language = python ? "python" : "javascript";

  /** The Python code never changes, so only the original matches it. */
  const isOriginal = () => editor.code === original;

  /** After any change of the code: old results are no longer true. */
  function changed() {
    output.textContent = isOriginal()
      ? printed?.textContent ?? ""
      : "Run the code to see the result.";
    refresh();
    onChange(isOriginal());
  }

  function refresh() {
    const isStale = language === "python" && !isOriginal();
    live.hidden = language === "python";
    // Results of changed code must not appear below the Python code.
    output.hidden = isStale;
    if (python) python.hidden = language !== "python";
    if (printed) printed.hidden = !isStale;
    const text = isStale ? HINTS.changed : HINTS[language];
    hint.innerHTML = text ?? javascriptHint;
    button("python").hidden = !python;
    for (const name of ["python", "javascript"])
      button(name).setAttribute("aria-pressed", String(name === language));
    showExpand();
  }

  function showExpand() {
    const isLong = output.scrollHeight > output.clientHeight + 1;
    button("expand").hidden = !isLong && !output.matches(".expanded");
  }

  /** What the reader looks at should not move when something above it does. */
  function inPlace(change) {
    const focus = document.activeElement;
    const isOutside = root.contains(focus) && !cell.contains(focus);
    const anchor = isOutside ? focus : tabs;
    const before = anchor.getBoundingClientRect().top;
    change();
    const moved = anchor.getBoundingClientRect().top - before;
    scrollBy({ top: moved, behavior: "instant" });
  }

  function show(name) {
    language = name;
    inPlace(refresh);
  }

  function print(text) {
    // Follow the output unless the reader has scrolled back.
    const end = output.scrollHeight - output.clientHeight;
    const follow = end - output.scrollTop < 4;
    output.append(text);
    if (follow) output.scrollTop = output.scrollHeight;
  }

  function setBusy(value) {
    isBusy = value;
    editor.readOnly = value;
    button("reset").disabled = value;
    runButton.textContent = value ? "Stop" : "Run";
    runButton.classList.toggle("busy", value);
    onBusy(value);
  }

  function say(text) {
    progress.textContent = text;
    onMessage(text);
  }

  async function run() {
    let started = false;
    if (!isOriginal()) show("javascript");
    inPlace(() => output.classList.add("used"));
    // Without its old text, the output would shrink and grow again at once.
    output.style.minHeight = `${output.offsetHeight}px`;
    output.textContent = "";
    setBusy(true);
    say("Loading the solver…");
    try {
      const solved = await runner.run(editor.code, (line) => {
        if (!started) say("Solving…");
        started = true;
        print(`${line}\n`);
      });
      if (solved) {
        say(`Finished in ${duration(solved.wallTime ?? 0)}.`);
        onSolved(solved);
      } else say("The code ran without solving a model.");
    } catch (error) {
      const stopped = error.name === "AbortError";
      print(`${started ? "\n" : ""}${error.message}\n`);
      say(stopped ? "Stopped." : `Your code did not finish: ${error.message}`);
    } finally {
      output.style.minHeight = "";
      setBusy(false);
      showExpand();
    }
  }

  /** Run the code, or stop it if it is running. */
  function toggle() {
    if (isBusy) runner.stop();
    else if (canRun()) run();
  }

  runButton.addEventListener("click", toggle);
  button("python").addEventListener("click", () => show("python"));
  button("javascript").addEventListener("click", () => show("javascript"));
  button("reset").addEventListener("click", () => {
    editor.code = original;
    progress.textContent = "";
    changed();
  });
  button("expand").addEventListener("click", ({ target }) => {
    const isExpanded = output.classList.toggle("expanded");
    target.setAttribute("aria-expanded", String(isExpanded));
    target.textContent = isExpanded ? "Show less" : "Show all";
    output.scrollTop = isExpanded ? 0 : output.scrollHeight;
  });
  editor.code = original;
  changed();
  return {
    toggle,
    get code() {
      return editor.code;
    },
    /** Replace the code and show it, for example after a click in a chart. */
    set code(text) {
      editor.code = text;
      changed();
      show("javascript");
    },
  };
}
