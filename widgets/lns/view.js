// The fixed parts of the neighborhood search, created in December 2026.
import { fieldView } from "../instances/field.js";
import { FORMAT } from "./cities.js";

export const SIZES = { min: 4, start: 10, max: 20 };

export const VIEW = `
  <p class="lns-title">Improve a tour with your clicks</p>
  <p>This tour visits all cities in a random order. Click anywhere, and CP-SAT
    connects the cities around your click in the best possible way while the rest
    of the tour stays as it is.</p>
  <p><strong>Try it:</strong> Look for places where the tour crosses itself. How few
    moves do you need until all crossings are gone?</p>
  <svg role="application" tabindex="0" aria-label="Map with a tour. Arrow keys
    choose a city, space improves the tour around it."></svg>
  <dl class="lns-numbers">
    <div><dt>Length</dt><dd data-number="length"></dd></div>
    <div><dt>Shorter than at the start</dt><dd data-number="saved"></dd></div>
    <div><dt>Moves</dt><dd data-number="moves"></dd></div>
  </dl>
  <p class="lns-status" role="status"></p>
  <div class="lns-row">
    <button type="button" name="auto">Run automatically</button>
    <button type="button" name="restart">Start over</button>
    <button type="button" name="random">New cities</button>
    <button type="button" name="capitals">European capitals</button>
    <label>Cities per move <input type="range" name="size" step="1"
      min="${SIZES.min}" max="${SIZES.max}" value="${SIZES.start}">
      <output></output></label>
  </div>
  ${fieldView("Cities as text", FORMAT)}
  <details class="lns-code"><summary>See and change the code of a move</summary>
    <p>Your next click uses it. Lines that it prints before the tour appear
      below.</p>
    <pre class="lns-output" tabindex="0" aria-label="Output" hidden></pre>
    <button type="button" name="reset">Reset the code</button>
  </details>`;

export const format = (n) => n.toLocaleString("en-US");
