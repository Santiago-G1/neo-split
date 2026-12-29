# Muse Glimmer 1.5 engine in Project-Neo

This directory contains the **Project-Muse** C++/CUDA engine and its OpenAI
server front-end, imported from the former `/root/neo/Project-Muse` checkout on
2026-12-28 (Muse Glimmer 1.5-30B, v18). It is a separate architecture from the
Qwen4 engine in `engine/`: its own GGUF loader, Q4_K kernels, KV/FWHT path,
DFlash2 drafter and `muse_probe serve` daemon. The engine does not link ggml or
llama.cpp. The server's tokenizer helper (`server/muse_tok.cpp`) reads the
vocabulary through llama.cpp's `libllama`; that is an external library only for
tokenization, not for inference.

`docs/PROJECT_MUSE.md` is the historical Project-Muse README with the full
measurement and optimization record. Commands there refer to the old checkout;
use this README for the integrated layout.

## Layout

```
models/museglimmer/
  CMakeLists.txt          # engine build (sm_60 only)
  build.sh                # reproducible CUDA 12.8 + clang++/g++ build
  src/                    # engine sources (Q4_K, attention, DFlash2, serve)
  server/muse_http.py     # OpenAI-compatible front-end (port 8090)
  server/muse_tok.cpp     # tokenizer helper (links libllama for vocabulary)
  server/build_tok.sh     # builds server/muse_tok
  reference/              # tokenizer/reference helpers from Project-Muse
  docs/PROJECT_MUSE.md    # historical Project-Muse documentation
```

Model files stay outside the repository, at their existing paths:

- `/opt/muse-models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`
- `/opt/muse-models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`

## Build

The production Project-Muse build used CUDA 12.8, `clang++` for C++, `g++` as
the CUDA host compiler and **sm_60 only**. `build.sh` preserves those defaults:

```bash
cd models/museglimmer
./build.sh
# optional: JOBS=2 ./build.sh; CUDA_HOME=... CXX=... CUDAHOSTCXX=... ./build.sh
./server/build_tok.sh        # needs /opt/llama.cpp headers and libllama (vocabulary only)
```

Outputs (ignored by git): `build/muse_probe`, `server/muse_tok`; the server
creates `server/vocab_pieces.bin` on first start if the cache is absent.

`build/muse_probe` is the same executable interface as before (`muse_probe <model>
probe`, `optest`, `attntest`, `decode`, `specdecode`, `prefill`, `ppl`, ...). See
`docs/PROJECT_MUSE.md` for the full command list and measurements.

## Server and service

The engine is served by `server/muse_http.py`; it uses the repository's Python
environment (`/root/neo/venv/bin/python`, which already has Jinja2). The
in-repo unit is in the repository and was installed as
`/etc/systemd/system/muse-server.service` on 2026-12-28 over the legacy
Project-Muse unit (legacy unit backed up; old checkout kept as fallback):

```bash
sudo cp deploy/muse-server.service /etc/systemd/system/muse-server.service
sudo systemctl daemon-reload
```

The unit starts:

```
/root/neo/venv/bin/python /root/neo/Project-Neo/models/museglimmer/server/muse_http.py
  --binary /root/neo/Project-Neo/models/museglimmer/build/muse_probe
  --muse-tok /root/neo/Project-Neo/models/museglimmer/server/muse_tok
  --tok-cache /root/neo/Project-Neo/models/museglimmer/server/vocab_pieces.bin
  --host 0.0.0.0 --port 8090 --max-ctx 262144 --max-chunk 128
  --n-draft 15 --model-id Muse-Glimmer-1.5-30B --reasoning-effort high
```

`deploy/muse-on.sh` / `deploy/muse-off.sh` perform the manual Qwen4/Muse swap
through `neo-server` and `muse-server`. The router in `router/` uses the same
`muse-server` service and `:8090` backend; with `--auto-swap` it starts/stops
the services on request (never by inactivity). Qwen4 and Muse do not fit in
VRAM at the same time on the 2×P100 host.

## Provenance and constraints

- Source imported from `/root/neo/Project-Muse` on 2026-12-28; the original
  checkout is left in place as legacy/backup. The installed `muse-server` unit
  was switched to the in-repo paths on the same day.
- No changes were made to the engine sources or `CMakeLists.txt` during import.
  The `muse_probe` MD5 can differ from the legacy binary because nvcc puts a
  path-derived hash in anonymous-namespace CUDA symbol names; normalized SASS
  is identical, and `muse_tok` is byte-identical.
- sm_60 only; KV q8_0/FWHT, context 262144; greedy Muse server and its current
  tokenizer/tool-call support are unchanged.
