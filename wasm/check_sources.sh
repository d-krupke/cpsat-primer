#!/bin/sh
# Compares every downloaded dependency with sources.lock; run by the Dockerfile.
# Created in December 2026. Fails on a different commit and on unlisted sources.
set -eu
for folder in out/_deps/*-src out/host_tools/build/_deps/*-src; do
  name=$(basename "$folder" -src)
  commit=$(git -C "$folder" rev-parse HEAD)
  if ! grep -qx "$commit $name" sources.lock; then
    echo "$folder is at $commit, which sources.lock does not list" >&2
    exit 1
  fi
  echo "ok: $name $commit"
done
