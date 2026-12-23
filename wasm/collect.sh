#!/bin/sh
# Collects the module, licenses, and checksums in dist/; run by the Dockerfile.
# Created in December 2026.
set -eu
mkdir -p dist
cp cpsat.mjs dist/
find out -name 'cpsat_core.mjs' -exec cp {} dist/ \;
find out -name 'cpsat_core.wasm' -exec cp {} dist/ \;

# OR-Tools downloads Eigen, but CP-SAT does not use it. Its GPL and LGPL texts
# would be misleading, so make sure that it is really not compiled in.
find out -name '*.d' | grep -q . || { echo "no dependency files" >&2; exit 1; }
if grep -rli --include='*.d' eigen out; then
  echo "Eigen is used now, so its licenses have to be listed" >&2
  exit 1
fi

# `libdlmalloc` is linked as well, but is in the public domain.
system=/emsdk/upstream/emscripten/system/lib
{
  echo "This module contains the following software."
  for folder in or-tools out/_deps/*-src \
    out/_deps/protobuf-src/third_party/utf8_range /emsdk/upstream/emscripten \
    $system/libc/musl $system/libcxx $system/libcxxabi $system/compiler-rt; do
    [ "$(basename "$folder")" = eigen3-src ] && continue
    found=false
    for file in "$folder"/LICENSE* "$folder"/COPYING* "$folder"/COPYRIGHT*; do
      [ -f "$file" ] || continue
      found=true
      printf '\n===== %s: %s =====\n\n' "$(basename "$folder" -src)" "$(basename "$file")"
      cat "$file"
    done
    $found || { echo "no license found in $folder" >&2; exit 1; }
  done
} > dist/LICENSES.txt
(cd dist && sha256sum cpsat.mjs cpsat_core.mjs cpsat_core.wasm LICENSES.txt > SHA256SUMS)
cat dist/SHA256SUMS
