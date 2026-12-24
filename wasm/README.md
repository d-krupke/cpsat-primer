# CP-SAT for the browser

Created in December 2026 for the interactive examples of the primer.

This folder compiles CP-SAT from the official OR-Tools sources to WebAssembly.
The website can then ship its own solver and does not have to load one from
somebody else's server. You only need Docker:

```sh
wasm/build.sh 16 # number of parallel jobs; writes to wasm/prebuilt/
```

The result is committed in `prebuilt/`, because the build takes minutes and the
file rarely changes. GitHub only checks it (`tests/test_wasm_prebuilt.py`): the
checksums must match, the sources in this folder must be the ones it was built
from, and it must solve a few models. So after changing something here, run the
build and commit `prebuilt/` as well. Do not edit the files in there by hand.

## How to use the result

```js
import { solve } from "./cpsat.mjs";
const response = await solve(
  model,
  { max_time_in_seconds: 5 },
  { onLog: (line) => console.log(line) },
);
```

`model`, the parameters, and the response are the JSON forms of `CpModelProto`,
`SatParameters`, and `CpSolverResponse`. `cpsat.mjs` explains how to follow the
solver's progress, stop it early, and check a model. Call it from a web worker,
because it blocks until the solver is done.

Nobody has to write models as JSON: `widgets/cpsat/cp_model.js` offers all of
Python's `cp_model` in JavaScript.

There is only one solver thread. Browsers allow more only on servers that send
two special headers, which GitHub Pages does not support. Usually, one thread
means one search strategy, which may be a bad one for your model. Here, all
strategies and neighborhood searches take turns instead (`interleave_search`), as
if they had many slow threads. This proves much better bounds and costs small
models about a millisecond. Pass `interleave_search: false` to only use the first
one; enumerating all solutions and assumptions do that by themselves, because
they need it.

## Why the result can be trusted

- The compiler image, OR-Tools, and all its dependencies are fixed by checksum
  or commit (`Dockerfile`, `sources.lock`). Anything else stops the build.
- After the download, everything is compiled and tested without network access.
- OR-Tools is changed in four places, all in the `Dockerfile`. Two are build
  settings: bzip2 is pinned, and the dependencies are linked statically. The
  others allow strategies to take turns in a browser, and make a turn ten times
  shorter, because solves in a browser only take seconds.
- A repeated build gave exactly the same module, so you can check the committed
  one by building it yourself.
- `SHA256SUMS` lists the checksums of the result, `LICENSES.txt` the licenses.

You still trust the official Emscripten image and the pinned sources themselves.

## Related work

Axel Wickman maintains [or-tools-wasm](https://github.com/Axelwickm/or-tools-wasm),
which brings many OR-Tools solvers and threads to the browser, and proposed the
primer's first interactive example. This folder does not contain code from it:
the primer only needs CP-SAT, and must not depend on or advertise a hosted
service.

## Files

| File                             | Purpose                                      |
| -------------------------------- | -------------------------------------------- |
| `Dockerfile`, `build.sh`         | the build                                    |
| `sources.lock`                   | expected commit of every dependency          |
| `check_sources.sh`, `collect.sh` | steps of the build                           |
| `cpsat_wasm.cc`, `cpsat.cmake`   | entry point in C++ and how it is linked      |
| `cpsat.mjs`                      | what websites import                         |
| `test.mjs`                       | checks the result, runs as part of the build |
| `prebuilt/`                      | the result; `INPUTS` has checksums of its sources |

## How to update OR-Tools

Change the commit in the `Dockerfile` and run the build. It stops at the first
dependency that differs and prints its new commit. Check that it is the one
OR-Tools asks for in `cmake/dependencies/CMakeLists.txt`, then put it into
`sources.lock`.
