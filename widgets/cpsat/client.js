// Runs JavaScript with CP-SAT in the background of a page, created in
// December 2026.
//
//   import { CodeRunner } from "../cpsat/client.js";
//   const runner = new CodeRunner();
//   const solved = await runner.run(code, (line) => console.log(line));
//   // An optional third function is called when the solver is loaded and begins.
//   solved?.status; // of the last solve, `undefined` if there was none
//   solved?.solution; // values of all variables in the order of creation
//   solved?.structure; // what charts need, see `structure.js`
//   runner.stop(); // makes a running `run` fail with an "AbortError"
//
// The code imports its modelling interface from "cpsat", see `cp_model.js`, and
// everything it prints arrives line by line. It runs in a web worker and cannot
// touch the page. Only run code that the reader can see: never take it from a
// link, for example. The solver (2.8 MB compressed) is downloaded with the first
// `run` and stays loaded until something is stopped or fails. A page can have many
// widgets, so only the last few keep it; the others load it again when needed.
const LOADED = 3;

export class CodeRunner {
  static #loaded = []; // runners with a worker, the last used one at the end
  #worker;
  #reject;

  run(code, onLine, onLoaded = () => {}) {
    if (this.#reject) throw new Error("The code is already running.");
    return new Promise((resolve, reject) => {
      this.#reject = reject;
      this.#worker ??= new Worker(new URL("worker.js", import.meta.url), {
        type: "module",
      });
      this.#keep();
      // Without a message, the browser could not even load the worker's files.
      const offline =
        "CP-SAT could not be loaded. Check your connection and try again.";
      this.#worker.onerror = (event) =>
        this.#fail(new Error(event.message || offline));
      this.#worker.onmessage = ({ data }) => {
        if ("line" in data) onLine(data.line);
        else if ("isLoaded" in data) onLoaded();
        else if ("error" in data) this.#fail(new Error(data.error));
        else {
          this.#reject = undefined;
          resolve(data.solved);
        }
      };
      this.#worker.postMessage(code);
    });
  }

  stop() {
    this.#fail(new DOMException("Stopped.", "AbortError"));
  }

  /** Remember this runner as the last used one and unload the oldest idle ones. */
  #keep() {
    const others = CodeRunner.#loaded.filter((runner) => runner !== this);
    CodeRunner.#loaded = [...others, this];
    const idle = others.filter((runner) => !runner.#reject);
    for (const runner of idle.slice(0, Math.max(0, others.length + 1 - LOADED)))
      runner.#unload();
  }

  #unload() {
    this.#worker?.terminate();
    this.#worker = undefined;
    CodeRunner.#loaded = CodeRunner.#loaded.filter((runner) => runner !== this);
  }

  #fail(error) {
    this.#unload();
    this.#reject?.(error);
    this.#reject = undefined;
  }
}
