#!/bin/sh
# Bundles the JavaScript part and collects everything with licenses and checksums
# in the given folder; run by the Dockerfile in the sources of or-tools-wasm.
# Created in December 2026.
set -eu
dist=$1
mkdir -p "$dist"
esbuild javascript/primer/ortools.ts --bundle --format=esm --platform=browser \
  --target=es2022 --minify-syntax --outfile="$dist/ortools.js"
cp javascript/build/javascript/wasm/cp_sat_runtime*.js \
  javascript/build/javascript/wasm/cp_sat_runtime*.wasm "$dist/"

# Eigen is compiled for two solvers that CP-SAT does not use, so it is not linked.
# Its many license texts would be misleading, but check that this remains true.
find build -name '*.d' | grep -q . || { echo "no dependency files" >&2; exit 1; }
if grep -rli --include='*.d' eigen build | grep -v '/pdlp/\|/math_opt/'; then
  echo "Eigen is used now, so its licenses have to be listed" >&2
  exit 1
fi

# `libdlmalloc` is linked as well, but is in the public domain.
system=/emsdk/upstream/emscripten/system/lib
{
  echo "or-tools-wasm by Axel Wickman, https://github.com/Axelwickm/or-tools-wasm,"
  echo "brings Google OR-Tools to JavaScript. These files are its CP-SAT part and"
  echo "contain the following software. The Apache License 2.0 of or-tools-wasm and"
  echo "OR-Tools comes first."
  for folder in . build/_deps/*-src build/_deps/protobuf-*-src/third_party/utf8_range \
    /emsdk/upstream/emscripten \
    $system/libc/musl $system/libcxx $system/libcxxabi $system/compiler-rt; do
    case "$folder" in
      .) name="or-tools-wasm and OR-Tools" ;;
      */eigen3-*) continue ;;
      build/_deps/*-src) name=$(basename "$folder" -src | sed 's/-[0-9a-f]*$//') ;;
      *) name=$(basename "$folder") ;;
    esac
    found=false
    for file in "$folder"/LICENSE* "$folder"/COPYING* "$folder"/COPYRIGHT*; do
      [ -f "$file" ] || continue
      found=true
      printf '\n===== %s: %s =====\n\n' "$name" "$(basename "$file")"
      cat "$file"
    done
    $found || { echo "no license found in $folder" >&2; exit 1; }
  done
  # The package has no license file, only a name and notices in its sources.
  protobuf=javascript/node_modules/@bufbuild/protobuf
  grep -q '"license": "(Apache-2.0 AND BSD-3-Clause)"' $protobuf/package.json
  printf '\n===== Protobuf-ES =====\n\n'
  echo "Copyright 2021-2026 Buf Technologies, Inc."
  echo "Apache License 2.0, see above. This applies to a part of it:"
  echo
  sed '/^\/\*/,$d; s|^// \{0,1\}||' $protobuf/dist/esm/wire/varint.js
} > "$dist/LICENSES.txt"
(cd "$dist" && sha256sum -- *.js *.wasm LICENSES.txt > SHA256SUMS && cat SHA256SUMS)
