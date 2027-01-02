#!/bin/bash
# Build serve/mg_vis (CPU) and serve/mg_vis-gpu (CUDA sm_60) from mg_vis.cpp.
# mg_vis-gpu needs the llama-cuda60 build with GGML_CUDA_FORCE_CUBLAS=ON:
# on Pascal ggml's MMQ/vec_dot paths accumulate quantized matmuls in fp16,
# whose 65504 ceiling overflows this projector's q8_0 FFN down-projection
# (values to ~1.8e5) -> Inf, then NaN rows after the final norm. cuBLAS in
# F32 (mg_vis sets GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32 when --gpu) is correct
# and only ~15-30% slower. Do not rebuild llama-cuda60 without the flag.
# llama.cpp: the CPU build (MG_VIS_LLAMA, default ../engine-m5n/build/llama.cpp)
# must be b4db4ebf8 or newer (the Glimmer projector, ggml-org/llama.cpp#35153);
# b8cf501a3 is too old and stops with 'unknown projector type: muse-glimmer-1.5'.
# 7e9975545 tested.
set -e
cd "$(dirname "$0")/.."   # engine-mg/
LC="${MG_VIS_LLAMA_CUDA60:-$PWD/build/llama-cuda60}"
if [ -d "$LC/build" ]; then
    cmake -S "$LC" -B "$LC/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 \
        -DGGML_CUDA_FORCE_CUBLAS=ON -DCMAKE_BUILD_TYPE=Release >/dev/null
    nice -n 10 make -C "$LC/build" -j4 mtmd llama
fi
L="${MG_VIS_LLAMA:-$PWD/../engine-m5n/build/llama.cpp}"
g++ -O2 -std=c++17 -I"$L/include" -I"$L/ggml/include" -I"$L/tools/mtmd" \
    -o serve/mg_vis serve/mg_vis.cpp \
    -L"$L/build/bin" -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,"$L/build/bin"
if [ -d "$LC/build" ]; then
    L="$LC"
    g++ -O2 -std=c++17 -DMG_FAST_VIS -I"$L/include" -I"$L/ggml/include" -I"$L/tools/mtmd" \
        -o serve/mg_vis-gpu serve/mg_vis.cpp \
        -L"$L/build/bin" -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,"$L/build/bin"
    echo "built serve/mg_vis and serve/mg_vis-gpu"
else
    echo "no $LC/build: skipping mg_vis-gpu (CPU mg_vis only)"
fi
