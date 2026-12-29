// Explains parts of a chart where the pointer is, created in December 2026:
//
//   explain(svg);   // once, for everything in it with `data-tip="Title\nMore"`
//
// A finger shows it by tapping, for a few seconds. All charts share one element,
// which is only for the eyes: say the same with an `aria-label`.
import { loadStyle } from "./style.js";

const GAP = 14; // between the pointer and the text, in pixels
const TAPPED = 4000; // milliseconds
let popup;
let timer;

function create() {
  popup = document.createElement("div");
  popup.className = "cpsat-tip";
  popup.hidden = true;
  popup.setAttribute("aria-hidden", "true");
  document.body.append(popup);
  addEventListener("scroll", hide, { passive: true });
}

function hide() {
  clearTimeout(timer);
  popup.hidden = true;
}

function show(text, { clientX, clientY }) {
  popup.textContent = text.replace(/\n\s+/g, "\n");
  popup.hidden = false;
  const { width, height } = popup.getBoundingClientRect();
  const { clientWidth } = document.documentElement;
  const left = Math.min(clientX - width / 2, clientWidth - width - 6);
  const above = clientY - height - GAP;
  popup.style.left = `${Math.max(6, left)}px`;
  popup.style.top = `${above < 6 ? clientY + GAP + 8 : above}px`;
}

export function explain(root) {
  loadStyle(new URL("tooltip.css", import.meta.url));
  if (!popup) create();
  const react = (event) => {
    // While dragging, the pointer belongs to something else.
    const isPressed = event.type === "pointermove" && event.buttons;
    const text = event.target.closest?.("[data-tip]")?.dataset.tip;
    if (!text || isPressed) return hide();
    show(text, event);
    clearTimeout(timer);
    if (event.pointerType === "touch") timer = setTimeout(hide, TAPPED);
  };
  root.addEventListener("pointermove", (event) => {
    if (event.pointerType !== "touch") react(event);
  });
  root.addEventListener("pointerdown", (event) => {
    if (event.pointerType === "touch") react(event);
    else hide();
  });
  root.addEventListener("pointerleave", (event) => {
    if (event.pointerType !== "touch") hide();
  });
}
