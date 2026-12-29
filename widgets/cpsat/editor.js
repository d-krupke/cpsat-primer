// A small JavaScript editor in the style of the book's listings, created in
// December 2026: a transparent text field exactly above the highlighted code.
import { loadStyle } from "./style.js";

const PARTS =
  /(?<c1>\/\/.*|\/\*[^]*?\*\/)|(?<s2>"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`)|\b(?<k>as|async|await|break|catch|class|const|continue|else|export|false|finally|for|from|function|if|import|in|let|new|null|of|return|throw|true|try|undefined|var|while)\b|\b(?<mi>\d[\d_.]*(?:e\d+)?)\b/g;

const escape = (text) =>
  text.replace(
    /[&<>]/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c],
  );

/** HTML with the class names of Pygments, which the website has colors for. */
export function highlight(code) {
  let html = "";
  let end = 0;
  for (const match of code.matchAll(PARTS)) {
    const [name] = Object.entries(match.groups).find(([, text]) => text);
    html += escape(code.slice(end, match.index));
    html += `<span class="${name}">${escape(match[0])}</span>`;
    end = match.index + match[0].length;
  }
  return html + escape(code.slice(end));
}

/** `onInput()` is only called for changes by the reader. */
export async function createEditor(label, onInput) {
  await loadStyle(new URL("editor.css", import.meta.url));
  const element = document.createElement("div");
  element.className = "listing code editor";
  element.innerHTML = `<div><pre aria-hidden="true"></pre><textarea
    spellcheck="false" autocapitalize="off" autocomplete="off" wrap="off"
    ></textarea></div>`;
  const [shown, field] = element.firstChild.children;
  field.setAttribute("aria-label", label);
  // The last line needs a character, or it would have no height.
  const render = () => (shown.innerHTML = `${highlight(field.value)} `);
  field.addEventListener("input", () => {
    render();
    onInput();
  });
  return {
    element,
    get code() {
      return field.value;
    },
    set code(text) {
      if (text === field.value) return;
      field.value = text;
      render();
    },
    set readOnly(value) {
      field.readOnly = value;
    },
  };
}
