# Muse Glimmer engine

The Muse Glimmer engine runs Muse-Glimmer-1.5-30B on two Tesla P100 16 GB GPUs
(sm_60) and exposes an OpenAI-compatible server. It is a separate C++/CUDA
engine with its own GGUF loader, Q4_K kernels, q8_0 KV cache, DFlash2 drafter
and `muse_probe` tool. The inference path does not link ggml or llama.cpp; the
tokenizer helper uses `libllama` for vocabulary only.

## Layout

```
models/museglimmer/
  CMakeLists.txt          # sm_60 build
  build.sh                # CUDA 12.8 + Clang build
  src/                    # engine sources
  server/muse_http.py     # OpenAI-compatible server (port 8090)
  server/muse_tok.cpp     # tokenizer helper
  server/build_tok.sh     # tokenizer build
  reference/              # tokenizer and reference helpers
```

## Model files

- Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
- dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf

Model files are not included. Pass their paths with `--model` and `--drafter`.

## Build

```bash
cd models/museglimmer
./build.sh
./server/build_tok.sh
```

`./server/build_tok.sh` needs llama.cpp headers and `libllama`; set `LLAMA_DIR`
if they are not in `/opt/llama.cpp`. Outputs are `build/muse_probe`,
`server/muse_tok`, and a tokenizer cache created on first start.

## Run

```bash
cd models/museglimmer
python3 server/muse_http.py \
  --model "$MUSE_GGUF" --drafter "$MUSE_DRAFTER" \
  --binary build/muse_probe --muse-tok server/muse_tok \
  --host 127.0.0.1
```

The command above binds to loopback on port 8090. For network access use
`--host 0.0.0.0` and, where needed, `--api-key`. An example systemd unit is in
[`deploy/muse-server.service`](../../deploy/muse-server.service); adjust its
paths to your installation.

## Performance

Reference measurements on 2× Tesla P100 16 GB, single request, q8_0 KV:

- **Decode:** 32.57 tokens/s with DFlash2 (`n_draft=15`); 13.88 tokens/s for
  the greedy target. Measured with a 128-token prompt and 128 steps at 4,096
  context.
- **Prefill:** 416.04 tokens/s at 2,048-token prompts and 352.27 tokens/s at
  512-token prompts. The 2,048-token reference used a 384-token chunk; the
  server default is `max-chunk 128`.

The engine was integrated from the Project-Muse project. See the repository
[README](../../README.md) for the overall model table and limits.
