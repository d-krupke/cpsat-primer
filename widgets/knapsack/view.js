// The fixed parts of the knapsack example, created in December 2026.
import { MAX_CAPACITY, MAX_ITEMS } from "./instance.js";

const image = new URL("platypus.webp", import.meta.url).href;

/** Above the code: which version of it is shown. */
export const TABS = `
  <div role="group" aria-label="Language of the example">
    <button type="button" name="python">Python</button>
    <button type="button" name="javascript">JavaScript, editable</button>
  </div>
  <button type="button" name="reset">Reset</button>`;

/** Below the editor: run it and see what the solver does. */
export const CONSOLE = `
  <div class="knapsack-row">
    <button form="knapsack" class="knapsack-solve">Solve with CP-SAT</button>
    <button type="button" name="expand" aria-controls="knapsack-output"
      >Full log</button>
    <span class="knapsack-progress" role="status"></span>
  </div>
  <pre class="knapsack-output" id="knapsack-output" tabindex="0"
    aria-label="Output"></pre>`;

/** The chart with everything that belongs to it. */
export const CHART = `
  <p class="knapsack-title" id="knapsack-title">Pack it yourself</p>
  <p>Every dot is an item. Click dots to pack them, and see how close you get
    before CP-SAT shows you the best packing. Drag a dot to change its weight and
    value, or open a file with your own items.</p>
  <p class="knapsack-paused">The chart is paused. It needs weights, values, and
    capacity as plain whole numbers in the code, for at most
    ${MAX_ITEMS.toLocaleString(
      "en-US",
    )} items, also before you can open a file. You can still solve your
    code.</p>
  <div class="knapsack-chart">
  <fieldset class="knapsack-row" aria-label="Problem">
    <label>Items <input type="number" name="size" required min="1"
      max="${MAX_ITEMS}" step="1"></label>
    <label>Capacity <input type="number" name="capacity" required min="0"
      max="${MAX_CAPACITY}" step="1"></label>
    <button type="button" name="random">New random items</button>
    <button type="button" name="open">Open CSV file</button>
    <input type="file" name="file" accept=".csv,.tsv,.txt,text/csv,text/plain"
      aria-label="CSV file" hidden>
  </fieldset>
  <svg role="application" tabindex="0" aria-label="Items by weight and value.
    Arrow keys go through the items, space packs one."></svg>
  <p class="knapsack-item" role="status"></p>
  <div class="knapsack-result">
    <div class="knapsack-platypus" aria-hidden="true">
      <img src="${image}" width="452" height="480" alt="">
      <div class="knapsack-coins"></div>
    </div>
    <div>
      <p class="knapsack-totals"></p>
      <div class="knapsack-bar"><div></div></div>
      <p class="knapsack-status" role="status"></p>
      <div class="knapsack-row">
        <button class="knapsack-solve">Solve with CP-SAT</button>
        <button type="button" name="empty">Empty the knapsack</button>
      </div>
    </div>
  </div>
  <details class="knapsack-items"><summary>Edit the items as text</summary>
    <p id="knapsack-format">Write one item per line, paste a table, or drop a CSV
      file anywhere on this example. Without names for the columns, the weight
      comes first. The line <code># capacity: 2000</code> is optional.</p>
    <p class="knapsack-error" id="knapsack-error" role="alert"></p>
    <fieldset><textarea name="text" rows="12" spellcheck="false"
      autocapitalize="off" autocomplete="off" aria-label="Items as text"
      aria-describedby="knapsack-format knapsack-error"></textarea></fieldset>
  </details>
  </div>
  <p class="knapsack-credit">Idea, first version, and platypus animation by
    <a href="https://github.com/d-krupke/cpsat-primer/pull/89">Axel Wickman</a>.
    Everything runs on your device, with a single solver thread. To use the code
    in your own project, install
    <a href="https://github.com/Axelwickm/or-tools-wasm">or-tools-wasm</a> and
    import from <code>"or-tools-wasm/cp-sat"</code> instead.</p>`;

export function element(name, className, html) {
  const created = document.createElement(name);
  created.className = className;
  created.innerHTML = html;
  return created;
}

export const format = (n) => n.toLocaleString("en-US");
export const duration = (seconds) =>
  seconds < 1
    ? `${Math.max(1, Math.round(seconds * 1000))} ms`
    : `${seconds.toFixed(1)} s`;

export function loadStyle() {
  return new Promise((resolve, reject) => {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = new URL("widget.css", import.meta.url).href;
    link.onload = resolve;
    link.onerror = () => reject(new Error("widget.css is missing"));
    document.head.append(link);
  });
}
