// Unfolds the complete program behind a code block, created in December 2026.
//
// The book generator writes a hidden button in front of such a block, see
// `full_code.py`. Its `data-parts` are the ids of templates with the code that has
// to run first; blocks share them. While it is unfolded, `copy` in `site.js` takes
// everything, and imports of what is now above are hidden.
for (const button of document.querySelectorAll(".unfold")) {
  const listing = button.closest(".listing");
  const { parts, lines } = button.dataset;
  let earlier;

  function label(isOpen) {
    button.setAttribute("aria-expanded", String(isOpen));
    button.textContent = isOpen ? "Show only this part" : "Show full code";
    if (isOpen) return;
    const note = document.createElement("span");
    note.textContent = `${lines} lines before this`;
    button.append(note);
  }

  function build() {
    const pre = document.createElement("pre");
    parts.split(" ").forEach((id, i) => {
      if (i) pre.append("\n");
      pre.append(document.getElementById(id).content.cloneNode(true));
    });
    pre.tabIndex = 0;
    pre.setAttribute("aria-label", "Code before this part");
    const box = document.createElement("div");
    box.className = "code earlier";
    box.append(pre);
    return box;
  }

  button.addEventListener("click", () => {
    const top = button.getBoundingClientRect().top;
    const isOpen = listing.classList.toggle("unfolded");
    if (isOpen) button.after((earlier ??= build()));
    else earlier.remove();
    label(isOpen);
    // The button stays under the pointer.
    scrollBy({
      top: button.getBoundingClientRect().top - top,
      behavior: "instant",
    });
  });
  label(false);
  button.hidden = false;
}
