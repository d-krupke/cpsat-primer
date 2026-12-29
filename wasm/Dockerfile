# Builds CP-SAT for the browser from or-tools-wasm, a package by Axel Wickman.
# Created in December 2026.
#
# Run it with `wasm/build.sh`; README.md explains the result and how to update.
# Only the first half may use the network. or-tools-wasm and npm compare every
# download with a checksum; compiling, bundling, and testing happen offline.

# emscripten/emsdk:6.0.8, the version that or-tools-wasm asks for
FROM emscripten/emsdk@sha256:f174124ff798a3ead1abef247d9a849c270b642d552fea500a42565ff210f765 AS build
ARG JOBS=8
ENV CMAKE_BUILD_PARALLEL_LEVEL=$JOBS
WORKDIR /build

# --- Fetch (network) ---------------------------------------------------------

# or-tools-wasm 2.2.2 with OR-Tools 9.15; the commit is a checksum as well
RUN git init -q src && cd src \
  && git fetch -q --depth 1 https://github.com/Axelwickm/or-tools-wasm.git \
    1f1ac23c39eaa20d9dd2f0b1d8c392d610c50334 \
  && git checkout -q FETCH_HEAD
WORKDIR /build/src
RUN npm ci --prefix javascript --ignore-scripts --no-audit --no-fund
ENV PATH=/build/src/javascript/node_modules/.bin:$PATH
# CP-SAT needs none of the optional solvers
RUN emcmake cmake -S . -B build -DBUILD_SHARED_LIBS=OFF \
    -DORTOOLS_WASM_USE_CLP=OFF -DORTOOLS_WASM_USE_CBC=OFF \
    -DORTOOLS_WASM_USE_KNAPSACK=OFF -DORTOOLS_WASM_USE_BOP=OFF \
    -DORTOOLS_WASM_USE_GLPK=OFF -DORTOOLS_WASM_USE_SCIP=OFF
# protoc has to run on this machine, so it is a separate, native build
RUN cmake --build build --target host_tools

# --- Compile (offline) -------------------------------------------------------

RUN --network=none \
  cmake --build build --target cp_sat_runtime cp_sat_runtime_asyncify
RUN --network=none mkdir -p javascript/build/javascript \
  && cp -r build/javascript/wasm javascript/build/javascript/ \
  && node scripts/patch_emscripten_runtime.mjs
COPY ortools.ts javascript/primer/
COPY collect.sh node.mjs test.mjs /build/
RUN --network=none /build/collect.sh /build/dist \
  && node /build/test.mjs /build/dist

FROM scratch
COPY --from=build /build/dist /
