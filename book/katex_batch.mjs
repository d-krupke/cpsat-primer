// Renders formulas to HTML while building the website, so that readers do not
// load a math library. Created in December 2026 for the book generator.
// stdin: [{tex, display}, ...]   stdout: [{html} | {error}, ...]
import katex from "katex";

let input = "";
for await (const chunk of process.stdin) input += chunk;

const results = JSON.parse(input).map(({ tex, display }) => {
  try {
    const html = katex.renderToString(tex, {
      displayMode: display,
      throwOnError: true,
      strict: "ignore",
    });
    return { html };
  } catch (error) {
    return { error: String(error.message) };
  }
});
process.stdout.write(JSON.stringify(results));
