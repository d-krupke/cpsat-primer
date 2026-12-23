// Runs JavaScript with CP-SAT in the background of a page, created in
// December 2026.
//
//   import { CodeRunner } from "../cpsat/client.js";
//   const runner = new CodeRunner();
//   const solved = await runner.run(code, (line) => console.log(line));
//   solved?.status; // of the last solve, `undefined` if there was none
//   solved?.solution; // values of all variables in the order of creation
//   solved?.structure; // what charts need, see `structure.js`
//   runner.stop(); // makes a running `run` fail with an "AbortError"
//
// The code imports its modelling interface from "cpsat", see `cp_model.js`, and
// everything it prints arrives line by line. It runs in a web worker and cannot
// touch the page. Only run code that the reader can see: never take it from a
// link, for example. The solver (2.4 MB compressed) is downloaded with the first
// `run` and stays loaded until something is stopped or fails.
export class CodeRunner {
  #worker;
  #reject;

  run(code, onLine) {
    if (this.#reject) throw new Error("The code is already running.");
    return new Promise((resolve, reject) => {
      this.#reject = reject;
      this.#worker ??= new Worker(new URL("worker.js", import.meta.url), {
        type: "module",
      });
      // Without a message, the browser could not even load the worker's files.
      const offline =
        "CP-SAT could not be loaded. Check your connection and try again.";
      this.#worker.onerror = (event) =>
        this.#fail(new Error(event.message || offline));
      this.#worker.onmessage = ({ data }) => {
        if ("line" in data) onLine(data.line);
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

  #fail(error) {
    this.#worker?.terminate();
    this.#worker = undefined;
    this.#reject?.(error);
    this.#reject = undefined;
  }
}
