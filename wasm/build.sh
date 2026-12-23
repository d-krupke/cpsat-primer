#!/bin/sh
# Builds CP-SAT for the browser into dist/wasm/. Created in December 2026.
# Usage: wasm/build.sh [number of parallel jobs, default 8]
set -eu
cd "$(dirname "$0")"
DOCKER_BUILDKIT=1 docker build --build-arg "JOBS=${1:-8}" --output ../dist/wasm .
ls -l ../dist/wasm
