// For the tests of all widgets, created in December 2026: `library` is
// `cp_model.js` with the real solver. Pass `skip` to tests that use it, because
// `wasm/prebuilt/` may be missing. Like the website build, this puts the solver
// next to the interface, but in a temporary folder.
import {
  cpSync,
  existsSync,
  mkdtempSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import "../../wasm/node.mjs";

const wasm = fileURLToPath(new URL("../../wasm/prebuilt", import.meta.url));
const built = existsSync(join(wasm, "ortools.js"));
export const skip = !built && "wasm/prebuilt is missing";
export let library;
/** Runs code like the website does; returns the structure of its last model. */
export let runCode;
if (built) {
  const folder = mkdtempSync(join(tmpdir(), "cpsat-widget-"));
  after(() => rmSync(folder, { recursive: true }));
  cpSync(wasm, folder, { recursive: true });
  cpSync(fileURLToPath(new URL(".", import.meta.url)), folder, {
    recursive: true,
  });
  // Browsers know from the page that these files are modules, Node does not.
  writeFileSync(join(folder, "package.json"), '{ "type": "module" }');
  library = await import(pathToFileURL(join(folder, "cp_model.js")));
  const { findStructure } = await import(
    pathToFileURL(join(folder, "structure.js"))
  );
  let count = 0;
  runCode = async (code) => {
    let structure;
    library.hooks.onSolved = ({ solution }, model) =>
      (structure = findStructure(model, solution));
    const file = join(folder, `code-${count++}.js`);
    writeFileSync(file, code.replace('from "cpsat"', 'from "./cp_model.js"'));
    await import(pathToFileURL(file));
    library.hooks.onSolved = undefined;
    return structure;
  };
}
