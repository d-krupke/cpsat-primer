// Tests of the editor without a browser, created in December 2026.
import assert from "node:assert/strict";
import { test } from "node:test";
import { highlight } from "./editor.js";

test("highlighting changes nothing but colors", () => {
  // Any other difference would shift the visible code against the cursor.
  const code = 'const a = "<b>"; // 1 & "2"\nfor (x of [1, 2e3]) `const ${a}`';
  const html = highlight(code);
  const text = html
    .replace(/<\/?span[^>]*>/g, "")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");
  assert.equal(text, code);
  assert.match(html, /<span class="k">const<\/span> a/);
  assert.match(html, /<span class="c1">\/\/ 1 &amp; "2"<\/span>/);
});
