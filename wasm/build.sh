#!/bin/sh
# Builds CP-SAT for the browser into wasm/prebuilt/. Created in December 2026.
# Usage: wasm/build.sh [number of parallel jobs, default 8]
set -eu
cd "$(dirname "$0")"
DOCKER_BUILDKIT=1 docker build --build-arg "JOBS=${1:-8}" --output prebuilt .
# What the module was built from; the tests notice if it changes afterwards.
sha256sum Dockerfile check_sources.sh collect.sh cpsat.cmake cpsat.mjs \
  cpsat_wasm.cc sources.lock > prebuilt/INPUTS
chmod 644 prebuilt/*
ls -l prebuilt
