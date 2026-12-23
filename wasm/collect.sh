#!/bin/sh
# Collects the module, licenses, and checksums in dist/; run by the Dockerfile.
# Created in December 2026.
set -eu
mkdir -p dist
cp cpsat.mjs dist/
find out -name 'cpsat_core.mjs' -exec cp {} dist/ \;
find out -name 'cpsat_core.wasm' -exec cp {} dist/ \;
{
  echo "This module contains the following software."
  for folder in or-tools out/_deps/*-src /emsdk/upstream/emscripten; do
    found=false
    for file in "$folder"/LICENSE* "$folder"/COPYING*; do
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
