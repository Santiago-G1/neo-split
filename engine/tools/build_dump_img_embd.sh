#!/bin/bash
# Oracle for the vision port: the mmproj output embeddings as llama.cpp/mtmd computes them.
# Links against the production llama.cpp build (read-only): libmtmd.so, libllama.so, libggml*.so.
set -e
cd "$(dirname "$0")"
L=${LLAMA_DIR:-/opt/llama.cpp}
B=${LLAMA_BUILD:-$L/build/bin}
g++ -O2 -std=c++17 dump_img_embd.cpp -I$L/include -I$L/ggml/include -I$L/tools/mtmd \
    -L$B -lmtmd -lllama -lggml-base -Wl,-rpath,$B -o dump_img_embd
echo "built $(pwd)/dump_img_embd"
