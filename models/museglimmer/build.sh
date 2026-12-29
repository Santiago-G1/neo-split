#!/bin/bash
# Build the Project-Muse engine from this repository (CUDA 12.8, sm_60 only).
# CUDA_HOME, CXX, CUDAHOSTCXX, CMAKE and JOBS may be overridden.
set -euo pipefail
cd "$(dirname "$0")"
B=${1:-build}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
CXX=${CXX:-/usr/bin/clang++}
CUDAHOSTCXX=${CUDAHOSTCXX:-/usr/bin/g++}
CMAKE=${CMAKE:-cmake}
JOBS=${JOBS:-$(nproc)}
if [ ! -f "$B/CMakeCache.txt" ]; then
  "$CMAKE" -S . -B "$B" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" \
    -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_CUDA_ARCHITECTURES=60
fi
"$CMAKE" --build "$B" -j "$JOBS"
