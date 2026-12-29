// The fixed parts of the knapsack example, created in December 2026.
import { MAX_CAPACITY, MAX_ITEMS } from "../instances/items.js";

const image = new URL("platypus.webp", import.meta.url).href;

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
    )} items, also before you can open a file. You can still run your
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
        <button type="button" class="knapsack-solve"
          data-label="Solve with CP-SAT">Solve with CP-SAT</button>
        <button type="button" name="swap" disabled>Back to my packing</button>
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
    <a href="https://github.com/d-krupke/cpsat-primer/pull/89">Axel Wickman</a>,
    whose <a href="https://github.com/Axelwickm/or-tools-wasm">or-tools-wasm</a>
    also brings the solver to your browser. Everything runs on your device, with a single solver thread.</p>`;

export const format = (n) => n.toLocaleString("en-US");
