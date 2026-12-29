#!/bin/bash
# Build server/muse_tok from source. It links llama.cpp's libllama for the
# vocabulary only (inference is entirely Project-Muse).
set -euo pipefail
cd "$(dirname "$0")"
LLAMA_DIR=${LLAMA_DIR:-/opt/llama.cpp}
CXX=${CXX:-/usr/bin/g++}
"$CXX" -O2 -std=c++17 \
  -I"$LLAMA_DIR/include" -I"$LLAMA_DIR/ggml/include" \
  muse_tok.cpp \
  -L"$LLAMA_DIR/build/bin" -L"$LLAMA_DIR/build-qs/bin" \
  -lllama \
  -Wl,-rpath,"$LLAMA_DIR/build/bin:$LLAMA_DIR/build-qs/bin" \
  -o muse_tok
