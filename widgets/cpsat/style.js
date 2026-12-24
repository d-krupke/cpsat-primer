// Loads the stylesheet of a module, created in December 2026:
//
//   await loadStyle(new URL("widget.css", import.meta.url));
const loaded = new Map(); // a page may have several examples

export function loadStyle({ href }) {
  if (!loaded.has(href)) loaded.set(href, load(href));
  return loaded.get(href);
}

function load(href) {
  return new Promise((resolve, reject) => {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = href;
    link.onload = resolve;
    link.onerror = () => reject(new Error(`${href} is missing`));
    document.head.append(link);
  });
}
