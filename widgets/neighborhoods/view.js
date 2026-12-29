// The fixed parts of the neighborhood widget, created in December 2026.
import { fieldView } from "../instances/field.js";

export const viewOf = ({ title, hint }) => `
  <p class="nb-title">Improve the solution with your clicks</p>
  <p class="nb-text"></p>
  <p class="nb-task"><strong>Try it:</strong> <span></span></p>
  <svg role="application" tabindex="0"></svg>
  <dl class="nb-numbers"></dl>
  <p class="nb-status" role="status"></p>
  <div class="nb-row">
    <button type="button" name="auto">Run automatically</button>
    <button type="button" name="restart">Start over</button>
    <button type="button" name="random">New problem</button>
    <label>Size of a move <input type="range" name="size" step="1">
      <output></output></label>
  </div>
  ${fieldView(`${title} as text`, hint)}
  <details class="nb-code"><summary>See and change the code of a move</summary>
    <p class="nb-given"></p>
    <pre class="nb-output" tabindex="0" aria-label="Output" hidden></pre>
    <button type="button" name="reset">Reset the code</button>
  </details>`;

/** What a move has done, in words. */
export function describe({ saved, isBest, isImpossible }, time, search) {
  if (saved > 0)
    return isBest
      ? `Better! CP-SAT needed ${time}.`
      : `Better! CP-SAT stopped after ${time} without a proof that this is the best.`;
  if (saved < 0) return "Worse than before, because of your changes.";
  if (isImpossible)
    return "The model has no solution, because of your changes.";
  if (search.isStuck) {
    if (!search.isProven)
      return "CP-SAT found nothing better anywhere, but it did not always finish in time. Try smaller moves.";
    const more =
      search.size < search.problem.size.max ? " Larger moves may help." : "";
    return `No move of this size improves it anymore: a local optimum.${more}`;
  }
  return isBest
    ? "This part is already as good as it can be. Try another one."
    : "CP-SAT found nothing better in time. Try a smaller move.";
}
