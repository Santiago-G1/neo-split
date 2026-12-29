# Project Neo Split

**Dual-GPU inference for Qwen4 and Muse Glimmer on NVIDIA Tesla P100.**

Project Neo Split is a from-scratch C++/CUDA inference engine for running
large language models across two Tesla P100 16 GB cards (sm_60). Qwen4-35B-A3B
uses a two-card layer split; Muse-Glimmer-1.5-30B runs in a separate engine
with DFlash2 speculative decoding. Both expose OpenAI-compatible APIs, and an
optional router presents them behind one endpoint.

## Highlights

- **Two-card layer split** for Qwen4, with cross-card prefill and decode pipelines.
- **Vision** on Qwen4, with up to four images per request.
- **Speculative decoding**: n-gram drafting for Qwen4 and DFlash2 for Muse Glimmer.
- **OpenAI-compatible serving** with streaming, tool calls and reasoning; Qwen4
  also supports image input.
- **Optional router** for both models, with request-driven backend swaps and one
  model resident at a time.

## Supported models

Reference measurements on 2× Tesla P100 16 GB (sm_60), single request, greedy
decoding. Decode is generated tokens/s; prefill is prompt tokens/s. `@N` is the
prompt length.

| Model | Weights / KV | Context (tokens) | Decode (tok/s) | Prefill (tok/s) |
| --- | --- | ---: | --- | --- |
| Qwen4-35B-A3B | IQ4_XS + PLE / q8_0 | 491,520 | 64–66 greedy; 96–97 speculative | 748 @ 71.5k; ~480 @ 2.3k |
| Muse-Glimmer-1.5-30B | Q4_K_XL + Q4_K_M / q8_0 | 262,144 | 13.9 greedy; 32.6 DFlash2 | 416 @ 2048; 352 @ 512 |

Reference runs: Qwen4 uses the two-card split with a 200-token prompt and 200
generated tokens; throughput was measured at 294,912 context on the IQ4_XS
reference build, and the speculative figure uses the cross-card pipeline with
n-gram drafting. Muse uses a 128-token prompt and 128 steps at 4,096 context;
DFlash2 uses the Q4_K_M drafter. Prefill prompt lengths are shown in the cells.
Weights, context, chunk sizes and decoding flags affect results. See [docs/SPLIT.md](docs/SPLIT.md)
and [models/museglimmer/README.md](models/museglimmer/README.md) for more detail.

## Requirements

- Two NVIDIA Tesla P100 16 GB GPUs (sm_60).
- Tested with NVIDIA driver 525–580, CUDA 12.6 (Qwen4 engine) and CUDA 12.8 (Muse engine).
- CMake 3.24+, a C++17 host compiler, Python 3.9+.
- Python packages from `setup/requirements.txt`, plus `numpy` and `Pillow` for the Qwen4 server.
- Model weights are not included.

## Build

Clone the repository and build both engines:

```bash
git clone https://github.com/Santiago-G1/neo-split.git
cd neo-split
./engine/build.sh
./models/museglimmer/build.sh
```

Both scripts target `sm_60`; do not add other CUDA architectures. The Muse
tokenizer helper has additional requirements; see
[models/museglimmer/README.md](models/museglimmer/README.md).

## Serve

Qwen4:

```bash
python3 server/solo_server.py "$QWEN4_GGUF" \
  --ctx 491520 --batch 2048 --layer-split 20
```

Set `SOLO_MMPROJ` or place `mmproj*.gguf` next to the model for vision. A network
bind requires an API key (`--api-key` or `NEO_API_KEY`) or `--no-key-on-network`.

Muse Glimmer:

```bash
python3 models/museglimmer/server/muse_http.py \
  --model "$MUSE_GGUF" --drafter "$MUSE_DRAFTER" \
  --binary models/museglimmer/build/muse_probe \
  --muse-tok models/museglimmer/server/muse_tok \
  --host 127.0.0.1
```

The optional router exposes both models on one port:

```bash
python3 router/neo_router.py --config router/router_models.json --auto-swap
```

Run the router as root (it manages the backend systemd services). Example
systemd units are in [`deploy/`](deploy); adjust their paths for your installation.

## API

The Qwen4 server implements `POST /v1/chat/completions`,
`POST /v1/completions`, `GET /v1/models`, `GET /health` and `GET /stats`. It
supports tool calls, reasoning content, streaming, `reasoning_effort` and up to
four base64-encoded images. The Muse server implements an OpenAI-compatible
`/v1/chat/completions` endpoint.

The router exposes `qwen4` and `museglimmer` (plus configured aliases) through
`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` and `/stats`.
Manual mode is the default; the bundled systemd unit enables request-driven
auto-swap. See [router/README.md](router/README.md).

Not supported by the Qwen4 server: `n > 1`, `logprobs` and `response_format`.

## Documentation

- [Muse Glimmer engine](models/museglimmer/README.md)
- [Multi-model router](router/README.md)
- [Split-path measurements](docs/SPLIT.md)
- [Vision notes](docs/VISION-PORT.md)
- [Changelog](CHANGELOG.md)

## Credits and license

Project Neo Split is based on [Project Neo](https://github.com/JahadTK/Project-Neo)
0.5.0 by JahadTK (MIT). The engine follows the GGUF format and quantization
definitions from [ggml/llama.cpp](https://github.com/ggml-org/llama.cpp); one
`ggml-common.h` header is used for block layouts. See [THIRD_PARTY.md](THIRD_PARTY.md)
for attributions and [LICENSE](LICENSE) for the MIT license.
