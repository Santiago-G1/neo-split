#!/bin/bash
# Build m5n_tok from source. It links llama.cpp's libllama for the
# vocabulary only (inference is entirely engine-mg).
set -euo pipefail
cd "$(dirname "$0")"
LLAMA_DIR=${LLAMA_DIR:-/opt/llama.cpp}
CXX=${CXX:-/usr/bin/g++}
OUT=${1:-../bin/m5n_tok}
mkdir -p "$(dirname "$OUT")"
"$CXX" -O2 -std=c++17 \
  -I"$LLAMA_DIR/include" -I"$LLAMA_DIR/ggml/include" \
  m5n_tok.cpp \
  -L"$LLAMA_DIR/build/bin" -L"$LLAMA_DIR/build-qs/bin" \
  -lllama \
  -Wl,-rpath,"$LLAMA_DIR/build/bin:$LLAMA_DIR/build-qs/bin" \
  -o "$OUT"
