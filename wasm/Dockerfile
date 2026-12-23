# Builds CP-SAT for the browser from source. Created in December 2026.
#
# Run it with `wasm/build.sh`; README.md explains the result and how to update.
# Only the first half may use the network. Every source is then compared with a
# fixed commit, and compiling, linking, and testing happen offline.

# emscripten/emsdk:7.0.5
FROM emscripten/emsdk@sha256:b65cf3fb6a6737d45401458342164e1e5a1f20b5917bc4dc6c445bae6a0f10c1 AS build
ARG JOBS=8
ENV CMAKE_BUILD_PARALLEL_LEVEL=$JOBS
WORKDIR /build

# --- Fetch (network) ---------------------------------------------------------

# OR-Tools v9.15; fetching by commit fails if the content is not the expected one
RUN git init -q or-tools && cd or-tools \
  && git fetch -q --depth 1 https://github.com/google/or-tools.git \
    551ad10d94835c99e5e1e684500d3db398c0e345 \
  && git checkout -q FETCH_HEAD
# OR-Tools takes bzip2 from a moving branch, so pin it like everything else. It
# also asks for shared dependencies, but the module has to be a single file.
COPY sources.lock .
RUN commit=$(awk '$2 == "bzip2" {print $1}' sources.lock) \
  && file=or-tools/cmake/dependencies/CMakeLists.txt \
  && sed -i "/GIT_TAG \"master\"/,/GIT_SHALLOW/{s/\"master\"/\"$commit\"/;s/SHALLOW TRUE/SHALLOW FALSE/}" $file \
  && grep -q "$commit" $file \
  && sed -i 's/BUILD_SHARED_LIBS ON/BUILD_SHARED_LIBS OFF/' $file
RUN emcmake cmake -S or-tools -B out -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_DEPS=ON -DBUILD_TESTING=OFF -DBUILD_SHARED_LIBS=OFF \
    -DENABLE_SHARED_LIB=OFF -DENABLE_STATIC_LIB=ON \
    -DBUILD_SAMPLES=OFF -DBUILD_EXAMPLES=OFF -DBUILD_FLATZINC=OFF \
    -DBUILD_MATH_OPT=OFF -DUSE_BOP=OFF -DUSE_COINOR=OFF -DUSE_GLPK=OFF \
    -DUSE_GUROBI=OFF -DUSE_HIGHS=OFF -DUSE_PDLP=OFF -DUSE_SCIP=OFF \
    -DUSE_XPRESS=OFF -DUSE_CPLEX=OFF
# protoc has to run on this machine, so it is a separate, native build
RUN cmake --build out --target host_tools
COPY check_sources.sh .
RUN ./check_sources.sh

# --- Compile (offline) -------------------------------------------------------

# For browsers, OR-Tools leaves out all search strategies but one, because the
# others usually run in threads. They can also take turns, see cpsat_wasm.cc. A
# turn takes one unit of time (seconds here), too long for solves of few seconds.
RUN --network=none file=or-tools/ortools/port/os.h \
  && sed -i '/defined(__EMSCRIPTEN__)/,/#endif/d' $file \
  && ! grep -q __EMSCRIPTEN__ $file \
  && grep -q 'SUPPORTS_THREADS 1' $file
RUN --network=none file=or-tools/ortools/sat/cp_model_solver.cc \
  && old='params->set_max_deterministic_time(1);' \
  && test "$(grep -cF "$old" $file)" = 1 \
  && sed -i 's/params->set_max_deterministic_time(1);/params->set_max_deterministic_time(0.1);/' $file
RUN --network=none \
  cmake out -DOR_TOOLS_PROTOC_EXECUTABLE=/build/out/host_tools/bin/protoc \
  && cmake --build out --target ortools
COPY cpsat.cmake cpsat_wasm.cc bind/
RUN --network=none echo 'include(/build/bind/cpsat.cmake)' >> or-tools/CMakeLists.txt \
  && cmake out && cmake --build out --target cpsat
COPY cpsat.mjs test.mjs collect.sh ./
RUN --network=none ./collect.sh && node test.mjs dist

FROM scratch
COPY --from=build /build/dist /
