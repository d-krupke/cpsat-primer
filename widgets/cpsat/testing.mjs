// For the tests of all widgets, created in December 2026: `library` is
// `cp_model.js` with the real solver. Pass `skip` to tests that use it, because
// `wasm/prebuilt/` may be missing. Like the website build, this puts the solver
// next to `cp_model.js`, but in a temporary folder.
import { cpSync, existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

const wasm = fileURLToPath(new URL("../../wasm/prebuilt", import.meta.url));
const built = existsSync(join(wasm, "cpsat.mjs"));
export const skip = !built && "wasm/prebuilt is missing";
export let library;
if (built) {
  const folder = mkdtempSync(join(tmpdir(), "cpsat-widget-"));
  after(() => rmSync(folder, { recursive: true }));
  cpSync(wasm, folder, { recursive: true });
  const target = join(folder, "cp_model.mjs");
  cpSync(fileURLToPath(new URL("cp_model.js", import.meta.url)), target);
  library = await import(pathToFileURL(target));
}
