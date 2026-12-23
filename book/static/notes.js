// Opens the explanations of code, created in December 2026. `web_render.py`
// marks the code as `.note` and puts the texts, in the same order, into the
// hidden `.note-texts` of the listing. They open on pointing, tapping, and
// keyboard focus; Enter goes on to a link in the text, Escape closes it.
const GAP = 6;
const popup = document.createElement("div");
popup.className = "note-popup";
popup.id = "note-popup";
popup.setAttribute("role", "tooltip");
popup.hidden = true;
document.body.append(popup);

let current;
let timer;

function show(note) {
  clearTimeout(timer);
  if (note === current) return;
  hide();
  const listing = note.closest(".listing");
  const index = [...listing.querySelectorAll(".note")].indexOf(note);
  const text = listing.querySelector(".note-texts").children[index];
  const code = document.createElement("div");
  code.className = "code";
  code.innerHTML = note.innerHTML;
  popup.replaceChildren(code, text.cloneNode(true));
  popup.hidden = false;
  current = note;
  note.classList.add("open");
  note.setAttribute("aria-describedby", popup.id);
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

const noteAt = (event) => event.target.closest?.(".note");

for (const note of document.querySelectorAll(".note")) {
  note.tabIndex = 0;
  note.setAttribute("role", "button");
}
document.addEventListener("pointerover", (event) => {
  if (event.pointerType === "touch") return;
  clearTimeout(timer);
  const note = noteAt(event);
  // The delays allow to pass over code and to reach a link in the text.
  if (note) timer = setTimeout(show, 100, note);
  else if (current && !popup.contains(event.target))
    timer = setTimeout(hide, 250);
});
document.addEventListener("focusin", (event) => {
  if (noteAt(event)) show(noteAt(event));
  else if (!popup.contains(event.target)) hide();
});
document.addEventListener("click", (event) => {
  if (noteAt(event)) show(noteAt(event));
});
document.addEventListener("pointerdown", (event) => {
  if (!noteAt(event) && !popup.contains(event.target)) hide();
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
