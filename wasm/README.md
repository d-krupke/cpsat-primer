# CP-SAT for the browser

Created in December 2026 for the interactive examples of the primer.

The solver comes from [or-tools-wasm](https://github.com/Axelwickm/or-tools-wasm)
by Axel Wickman, who brought Google's OR-Tools to JavaScript, with a modelling
interface that closely follows Python's. This folder builds its CP-SAT part from
the unchanged sources, so that the website can serve everything itself. You only
need Docker:

```sh
wasm/build.sh 16 # number of parallel jobs; writes to wasm/prebuilt/
```

The result is committed in `prebuilt/`, because the build takes minutes and
rarely changes. GitHub only checks it (`tests/test_wasm_prebuilt.py`): the
checksums must match, the sources in this folder must be the ones it was built
from, and it must solve a few models. So after changing something here, run the
build and commit `prebuilt/` as well. Do not edit the files in there by hand.

## How to use the result

```js
import { CpModel, solve } from "./ortools.js";
const model = new CpModel();
model.maximize(model.newIntVar(0, 10, "x"));
const response = await solve(
  model.modelProto,
  { maxTimeInSeconds: 5 },
  { onLog: (line) => console.log(line) },
);
```

`CpModel`, `Domain`, `sum`, and so on are the classes of or-tools-wasm, which
documents them. `ortools.ts` adds `solve`, which reports the progress while a page
with one thread is searching, and explains how to follow and stop it. Call it from
a web worker, because it blocks until the solver is done. The examples of the
primer import `widgets/cpsat/cp_model.js`, which also has a `CpSolver` like in
Python.

There is only one solver thread. Browsers allow more only on servers that send
two special headers, which GitHub Pages does not support. Usually, one thread
means one search strategy, which may be a bad one for your model. Here, all
strategies and neighborhood searches take turns instead (`interleaveSearch`), as
if they had many slow threads. Pass `interleaveSearch: false` to only use the
first one; enumerating all solutions and assumptions do that by themselves,
because they need it.

The module exists twice, but a reader only loads one of them. The smaller one
needs JSPI, a feature that not all browsers have yet; the others get the one with
`asyncify` in its name.

## What the build does

- The compiler image and or-tools-wasm are fixed by checksum and commit in the
  `Dockerfile`. or-tools-wasm does the same for OR-Tools' dependencies and its
  JavaScript packages.
- Only the downloads and the native build of protobuf's compiler have network
  access. CP-SAT is compiled, bundled, and tested without.
- The solvers that CP-SAT does not need are switched off with the options of
  or-tools-wasm. This keeps the download small.
- `SHA256SUMS` lists the checksums of the result, `LICENSES.txt` the licenses.

## Files

| File                    | Purpose                                             |
| ----------------------- | --------------------------------------------------- |
| `Dockerfile`, `build.sh` | the build                                          |
| `ortools.ts`            | what websites import, bundled to `ortools.js`       |
| `collect.sh`            | bundles, and collects licenses and checksums        |
| `test.mjs`              | checks the result, runs as part of the build        |
| `node.mjs`              | lets Node run the files for browsers in tests       |
| `prebuilt/`             | the result; `INPUTS` has checksums of its sources   |

## How to update

1. Choose a commit of or-tools-wasm and read what changed since the one in the
   `Dockerfile`, especially build scripts, dependencies, and what the code loads
   or prints. If the compiler version changed, use the image that it asks for.
2. Put the new commit into the `Dockerfile` and run `wasm/build.sh`.
3. Run all tests of the primer. They compare the models with Python's, solve all
   examples in browsers, and check that nothing is loaded from other servers.
4. Commit this folder with `prebuilt/`.

The primer describes OR-Tools 9.15, so prefer a commit with that version until the
text is updated.
