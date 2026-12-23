// Placeholder for the interactive knapsack example, created in December 2026.
// It shows how a widget plugs into the site: the page contains the static
// version, and `mount` may add to it or replace it. The solver comes later.
export function mount(element) {
  const note = document.createElement("p");
  note.className = "widget-note";
  note.textContent =
    "Placeholder: this example will become editable and run in your browser.";
  element.prepend(note);
}
