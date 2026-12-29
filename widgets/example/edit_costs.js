// Changing the cost of an edge where it is drawn, created in December 2026.
// Labels with `data-edge` can be clicked, or chosen with the keyboard. A text field
// then covers the label until Enter, Escape, or a click somewhere else.
import { LARGEST } from "./circuit_code.js";

/** `onCost(key, cost)` is only called for another valid number. */
export function editCosts(frame, onCost) {
  let field;
  frame.tabIndex = -1;

  function open(label) {
    const { edge, cost } = label.dataset;
    field?.remove();
    const own = document.createElement("input");
    field = own;
    Object.assign(own, { type: "number", step: 1, required: true });
    Object.assign(own, { min: -LARGEST, max: LARGEST, value: cost });
    own.className = "cost-field";
    own.setAttribute("aria-label", label.getAttribute("aria-label"));
    const [box, outer] = [label, frame].map((e) => e.getBoundingClientRect());
    own.style.left = `${box.x + box.width / 2 - outer.x}px`;
    own.style.top = `${box.y + box.height / 2 - outer.y}px`;
    frame.append(own);
    own.select();

    /** `isBack`: whoever used the keyboard goes on from the same label. */
    function close({ isUsed, isBack }) {
      if (field !== own) return; // removing it is another blur
      field = undefined;
      const isNew = own.checkValidity() && own.valueAsNumber !== Number(cost);
      own.remove();
      // The cell keeps what has the focus in its place on the screen.
      frame.focus({ preventScroll: true });
      if (isUsed && isNew) onCost(edge, own.valueAsNumber);
      if (isBack) frame.querySelector(`[data-edge="${edge}"]`)?.focus();
    }
    own.addEventListener("blur", () => close({ isUsed: true }));
    own.addEventListener("keydown", (event) => {
      if (event.key === "Escape") close({ isBack: true });
      else if (event.key !== "Enter") return;
      else if (own.reportValidity()) close({ isUsed: true, isBack: true });
      event.preventDefault();
    });
  }

  frame.addEventListener("click", (event) => {
    const label = event.target.closest("[data-edge]");
    if (label) open(label);
  });
  frame.addEventListener("keydown", (event) => {
    const label = event.target.closest("[data-edge]");
    if (!label || (event.key !== "Enter" && event.key !== " ")) return;
    event.preventDefault();
    open(label);
  });
}
