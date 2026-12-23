// Loads the stylesheet of a module, created in December 2026:
//
//   await loadStyle(new URL("widget.css", import.meta.url));
export function loadStyle(url) {
  return new Promise((resolve, reject) => {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = url;
    link.onload = resolve;
    link.onerror = () => reject(new Error(`${url} is missing`));
    document.head.append(link);
  });
}
