// Opens the explanations of code, created in December 2026. `web_render.py` puts
// them into the hidden `.note-texts` of the listing; `data-note` is the number of
// the one that belongs to a name or to the (i) at the end of a line. They open on
// pointing, tapping, and keyboard focus; Enter goes on to a link in the text,
// Escape closes it.
const GAP = 6;
const popup = document.createElement("div");
popup.className = "note-popup";
popup.id = "note-popup";
popup.setAttribute("role", "tooltip");
popup.hidden = true;
document.body.append(popup);

let current;
let timer;

function show(owner) {
  clearTimeout(timer);
  if (owner === current) return;
  hide();
  const notes = owner.closest(".listing").querySelector(".note-texts");
  const note = notes.children[owner.dataset.note].cloneNode(true);
  popup.replaceChildren(...note.children);
  popup.hidden = false;
  current = owner;
  owner.classList.add("open");
  owner.setAttribute("aria-describedby", popup.id);
  place();
}

function hide() {
  clearTimeout(timer);
  current?.classList.remove("open");
  current?.removeAttribute("aria-describedby");
  current = undefined;
  popup.hidden = true;
}

/** Below the code if there is room, and always inside the window. */
function place() {
  if (!current) return;
  const code = current.getBoundingClientRect();
  const { width, height } = popup.getBoundingClientRect();
  const { clientWidth, clientHeight } = document.documentElement;
  if (code.bottom < 0 || code.top > clientHeight) return hide();
  const below = code.bottom + GAP;
  const fits = below + height < clientHeight || code.top < height + GAP;
  const left = Math.min(code.left, clientWidth - width - 12);
  popup.style.left = `${Math.max(12, left)}px`;
  popup.style.top = `${fits ? below : code.top - GAP - height}px`;
}

const ownerAt = (event) => event.target.closest?.("[data-note]");

for (const info of document.querySelectorAll(".line-note")) info.hidden = false;
// Tab stops only at names of CP-SAT; one at every variable would be in the way.
for (const name of document.querySelectorAll(".name.main")) {
  name.tabIndex = 0;
  name.setAttribute("role", "button");
}
for (const code of document.querySelectorAll(".listing:has(.name)"))
  code.classList.add("explained");

document.addEventListener("pointerover", (event) => {
  if (event.pointerType === "touch") return;
  clearTimeout(timer);
  const owner = ownerAt(event);
  // The delays allow to pass over code and to reach a link in the text.
  if (owner) timer = setTimeout(show, current ? 100 : 200, owner);
  else if (current && !popup.contains(event.target))
    timer = setTimeout(hide, 250);
});
document.addEventListener("focusin", (event) => {
  if (ownerAt(event)) show(ownerAt(event));
  else if (!popup.contains(event.target)) hide();
});
document.addEventListener("click", (event) => {
  if (ownerAt(event)) show(ownerAt(event));
});
document.addEventListener("pointerdown", (event) => {
  if (!ownerAt(event) && !popup.contains(event.target)) hide();
});
document.addEventListener("keydown", (event) => {
  if (!current) return;
  if (event.key === "Enter" && event.target === current)
    popup.querySelector("a")?.focus();
  if (event.key === "Escape") {
    if (popup.contains(event.target)) current.focus();
    hide();
  }
});
addEventListener("scroll", place, { passive: true, capture: true });
addEventListener("resize", place);
