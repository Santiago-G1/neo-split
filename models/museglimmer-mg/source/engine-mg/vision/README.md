# Muse Glimmer vision build

`mg_vis`/`mg_vis-gpu` encode pictures with llama.cpp's `mtmd` and the
Glimmer projector. The wrapper source is `../serve/mg_vis.cpp`; the deployed
libraries and wrapper correspond to llama.cpp `7e9975545` plus
`llama-vis.patch`.

Apply the patch to that llama.cpp revision, build it for `sm_60` with the
F32 cuBLAS path required by the projector, then build the wrapper:

```bash
git -C /path/to/llama.cpp apply /path/to/llama-vis.patch
cmake -S /path/to/llama.cpp -B /path/to/llama.cpp/build-cuda \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 \
    -DGGML_CUDA_FORCE_CUBLAS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /path/to/llama.cpp/build-cuda --target mtmd llama -j4
MG_VIS_LLAMA_CUDA60=/path/to/llama.cpp \
    ../serve/build_mg_vis.sh
```

`mg_vis.cpp` sets `GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` for the GPU build. Do
not enable the native Pascal MMQ path without re-validating the projector
embeddings: its fp16 accumulation overflows `ffn_down`.
