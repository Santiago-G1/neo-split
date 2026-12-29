# Project Neo Split

**Qwen4-35B-A3B on two Tesla P100 (sm_60) in layer split.**

> Based on Project Neo 0.5.0 by JahadTK — https://github.com/JahadTK/Project-Neo (MIT licence, original commit history preserved).

> **Almost all of this code was vibecoded** — it was written with AI coding agents under human direction. The
> measurements and the verification are real and are recorded in [docs/SPLIT.md](docs/SPLIT.md) and
> [docs/VISION-PORT.md](docs/VISION-PORT.md); review the code accordingly.

Project Neo Split is the homelab branch of Project Neo. Instead of keeping a complete copy of the model on each
card, it splits the 40 trunk layers across two cards and runs one request through both: card 0 executes layers
0..N and card 1 executes layers N..40 plus the head. The cards cooperate on the same sequence, so one request
needs both cards. The engine is still a from-scratch CUDA engine for sm_60; it does not link ggml or llama.cpp
(one ggml header is borrowed for the quantized block layouts).

The homelab build serves text and images through the same OpenAI-compatible endpoint. The vision tower (mmproj
qwen3vl_merger) lives on card 0. Speculative drafting (n-gram lookup plus a cross-card pipeline) is enabled by
default; MTP drafting is opt-in and did not pay off in the measurements.

## What this repo adds vs 0.5.0

- **Two-card layer split** — 17/23 first, 20/20 now, with a per-chunk prefill pipeline (two stages, two pinned
  buffers) and a decode pipeline between the cards.
- **Vision path** — mmproj projector, Pillow-compatible bicubic preprocess, server-side encode + cache, up to
  4 images per request, multi-image API.
- **Speculative drafting** — n-gram lookup with an adaptive window and batch verification; cross-card
  speculative pipeline with device-state snapshot/rollback and 2-gram/1-gram fallbacks; MTP block on the last
  stage, opt-in.
- **Server fixes** — SSE keepalive sent as real data chunks, `finish_reason` `stop`/`tool_calls` from the
  end-of-generation token, per-request prompt/decode timing log, multi-image requests and the encoded-image
  cache.
- **Engine fixes** — IQ4_NL tensors (PLE), the half2 decomposition self-check split onto
  `SOLO_GEMM_H2_CHECK`, a q8_1 activation-rounding test knob, and the quantized token-embedding row fix used
  by MTP.

## Measured numbers

All from the two-card homelab host. Decode figures are from the standalone harness with a 200-token corpus
prompt and 200 generated tokens, greedy; details, rounds and negative results are in
[docs/SPLIT.md](docs/SPLIT.md) and [docs/VISION-PORT.md](docs/VISION-PORT.md).

| measurement | result |
|---|---|
| decode, no drafting | 64-66 t/s |
| decode, n-gram lookup in batches | 83.6 t/s |
| decode, speculative pipeline at 17/23 | 88.5 t/s |
| decode, speculative pipeline at 20/20 | 96-97 t/s |
| production image request | 74.6 t/s |
| vision encode, 768×768 | 523 ms |
| perplexity | unchanged, 5.5632 |
| context / KV | 294,912 tokens, KV q8_0 |
| VRAM at 20/20 | GPU0 9.59 + 1.60 GB, GPU1 9.97 + 1.60 GB |

The VRAM figures are weights + KV per card at context 294,912; the vision tower adds about 1.2 GB on GPU0.
Decode without drafting was already near the bandwidth ceiling (~87 % of 74 t/s); the gain comes from
validating several tokens per pass, not from reading fewer weights.

## Requirements

| | |
| --- | --- |
| cards | two Tesla P100 16 GB (sm_60). The split path needs both cards for one request. |
| driver | NVIDIA driver 525 to 580, proprietary kernel module. 580 is the last branch that supports the P100. |
| toolkit | CUDA 12.x with sm_60 support (12.6 tested; CUDA 13 dropped sm_60). gcc 13 or older for CUDA 12.6. |
| build tools | CMake 3.24 or newer, a host C++ compiler, Python 3.9+ for the server (`jinja2`, `tokenizers`, `numpy`, `Pillow`). |
| model | SC117 abliterated UD-IQ4_XS split across two GGUF shards, with the PLE IQ4_NL table, plus an F16 `qwen3vl_merger` mmproj. The homelab path is `/var/lib/llama/models/qwen4/sc117-abl-UD-IQ4_XS-00001-of-00002.gguf`. |
| memory | 8 GB minimum. The n-gram table (41 GB) and PLE table (11.5 GB) can stay on the SSD (`SOLO_NGRAM=ssd`); the homelab CT has 12 GB and uses that mode. A 64 GB host can keep the tables in RAM. |
| drive | SSD. Both tables are read from it in `SOLO_NGRAM=ssd` mode. |
| processor | any 64-bit x86 CPU; AVX2 is not required. |

## Build

The split engine is built from source. The default CUDA architecture is sm_60; keep it that way, because the
Pascal tuning is gated on sm_60 and adding another architecture silently disables it.

```bash
git clone git@github.com:Santiago-G1/neo-split.git
cd neo-split
CUDA_HOME=/usr/local/cuda-12.6 CUDAHOSTCXX=g++-13 ./engine/build.sh
```

`engine/build.sh` configures and builds into `engine/build` with `-DCMAKE_CUDA_ARCHITECTURES=60`. The same,
by hand:

```bash
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_ARCHITECTURES=60
cmake --build engine/build -j"$(nproc)"
```

This produces `engine/build/libsolo_api.so` (the library the server loads), `solo_split`, `solo_cli`,
`test_vision` and the reference tests. If the library is built in another directory, pass `--lib` to the server.
The homelab production build used `engine/build-vision/libsolo_api.so`.

## Run

```bash
export SOLO_NGRAM=ssd
export SOLO_GEMM_H2=0
/root/neo/venv/bin/python server/solo_server.py \
  /var/lib/llama/models/qwen4/sc117-abl-UD-IQ4_XS-00001-of-00002.gguf \
  --host 0.0.0.0 --port 8080 --ctx 294912 --batch 2048 \
  --layer-split 20
```

- `--layer-split N` puts trunk layers 0..N on card 0 and N..40 plus the head on card 1. The split was 17/23
  first and 20/20 now. `--layer-split 0` disables the split and uses the single-card engine.
- `--ctx` and `--batch` are the context and prompt batch. The homelab uses 294,912 and 2048.
- `--lib PATH` selects the `libsolo_api.so` to load (default: `engine/build/libsolo_api.so`).
- The mmproj is found next to the model (`mmproj*.gguf`) or via `SOLO_MMPROJ`; vision is only available on the
  split path.
- For a network bind without an API key, the server requires `--no-key-on-network` (or an API key via
  `NEO_API_KEY`/`--api-key`). The homelab unit uses `--no-key-on-network` on the trusted LAN.

The production service is [`deploy/neo-server.service`](deploy/neo-server.service), a copy of the homelab unit.
It sets `SOLO_NGRAM=ssd`, `SOLO_GEMM_H2=0`, `--ctx 294912 --batch 2048 --layer-split 20`, and runs
`server/solo_server.py`. Copy it to `/etc/systemd/system/` and enable it if you want the same setup.

On the split path, drafting is controlled by the request (`"draft": false` disables the n-gram lookup for
that request) and the `SOLO_SPLIT_*` environment switches below. The generic `--no-mtp` and `--no-lookup`
flags configure the single-card engine, not the split engine.

## The two-card layer split

There are 40 trunk layers plus the head. Card 0 runs the first stage (layers 0..N), card 1 runs the second
stage (layers N..40 plus the head), and the residual/KV state crosses the two stages. The first split was
17/23: 17 layers on card 0 and 23 plus the head on card 1. It made card 1 the bottleneck. With the speculative
pipeline, a hit costs max(A, B); 20/20 balances the stages and measured 96-97 t/s against 88.3 t/s at 17/23.

- **Prefill** is a two-stage per-chunk pipeline: two threads and two pinned buffers. Each stage works on a
  chunk while the other stage works on the previous/next one.
- **Decode** is sequential per token unless the speculative pipeline is active: while card 1 processes token
  i, card 0 speculates the next token. A wrong guess is rolled back from a device snapshot.
- **KV** is q8_0 on each card. At context 294,912 it takes 1.60 GB per card.
- **Vision** runs on card 0 (mmproj encode and injection).
- The split engine is one request at a time; it has no parking/handover and no prefix reuse. Those upstream
  features belong to the single-card/multi-card data-parallel path, not this one.

## Vision

The homelab model uses a qwen3vl_merger projector (`mmproj`, F16). The server:

- detects `image_url`/`image` content parts with `data:` base64 URLs;
- preprocesses with a Pillow-compatible bicubic resize and normalization;
- encodes with the mmproj on card 0 and injects the image rows into the prefill at the `<|image_pad|>`
  positions;
- caches encoded rows by image bytes and by pixel hash (an LRU of 8; a re-saved copy of the same picture
  still hits);
- accepts up to 4 images per request; a fifth returns HTTP 400.

A 768×768 image is 576 tokens and took 523 ms to encode in production (520 ms best of 5 on the bench). The
vision tower adds about 1.2 GB of VRAM on GPU0 and is loaded and warmed up at startup. The image tokens cost
about the same per token in prefill as text. See [docs/VISION-PORT.md](docs/VISION-PORT.md) for the contract,
validation, optimization history and measured limits.

`SOLO_IMAGE_MAX_TOKENS` (default 1024) caps the image token budget and therefore the resolution of large
images.

## Speculative drafting

- **N-gram lookup** — a 3-token index over the generated sequence proposes a continuation; the adaptive window
  picks how many tokens to verify, using the measured acceptance. Verification runs `last + K` tokens in one
  batch through both stages and commits only the accepted prefix. It is on by default; `SOLO_SPLIT_LOOKUP=0`
  or the request field `"draft": false` disables it.
- **Cross-card pipeline** — while card 1 runs the current token, card 0 computes the residual for a guessed
  next token. Card 0's state is saved in VRAM (D2D, 29.9 MB) before speculating; a miss loads the snapshot
  (0.1 ms) and recomputes with the real token. Guesses come from the 3-gram lookup, then the last repeated
  2-gram, then a 1-gram fallback. It is on by default; `SOLO_SPLIT_PIPE=0` disables it.
- **MTP** — the last stage can load the MTP block with `SOLO_SPLIT_MTP=1` (off by default). It measured 58 %
  acceptance but no net gain (66.2 vs 67.1 t/s), so it stays opt-in.
- The speculative results are bit-identical to the serial path (T=1 forwards, verified token ids). The PPL
  calculation does not go through the speculative step.

## Server and API

The server speaks the OpenAI chat completions API at `http://HOST:PORT/v1`. The model name can be anything;
`/v1/models` returns `qwen4-35b-a3b`. One request runs at a time on the split pair.

- **Tool calls** as with OpenAI: `tools` in, `tool_calls` out, streamed or not, several in one answer,
  arguments in the types the tool schema asks for. `tool_choice`: `auto`, `none`, `required` or a named
  function; `parallel_tool_calls: false` gives one call at a time. Text that is not a complete, well-formed
  call to one of your tools comes back as text.
- **Reasoning** comes back as `reasoning_content`. Clients that send it back with the history keep the
  model's reasoning in the conversation.
- **Streaming** sends data chunks (not SSE comments) as a keepalive while the prompt is read, so clients with
  stale-stream detectors do not time out. A natural stop or a tool call is reported as `finish_reason`
  `stop` or `tool_calls`; the end-of-generation token is returned for that classification.
- **Images**: up to 4 `data:` image URLs per request on the split path (see [Vision](#vision)).
- **Timing log**: one line per request in the journal with prompt/decode time and draft counts
  (`SOLO_TIMING_LOG=0` disables it).
- **Network access**: the server listens on localhost unless you choose otherwise; a network bind needs an
  API key unless `--no-key-on-network` is given.
- **Text stays text**: control tokens such as `<|im_end|>` inside a message, a file or a tool result are read
  as ordinary characters. `/v1/completions` takes raw prompts, control tokens included.
- **Keys**: `NEO_API_KEY` or `--api-key` requires `Authorization: Bearer KEY`.
- **Not supported**: `n` above 1, `logprobs`, `response_format` (ignored).

Endpoints:

- `POST /v1/chat/completions`
- `POST /v1/completions` and `POST /completion` (llama.cpp style, with llama.cpp-style `timings`)
- `GET /v1/models`, `GET /health`, `GET /stats`

Request fields: `max_tokens` (or `max_completion_tokens`, `n_predict`), `temperature`, `top_p`, `top_k`,
`min_p`, `seed`, `stop`, `stream`, `stream_options.include_usage`, and:

- `reasoning_effort`: `off`, `low`, `high` or `xhigh` (also `none`, `minimal`, `medium`, `max` as aliases), or
  `chat_template_kwargs: {"enable_thinking": false}`. The server default is `xhigh`.
- `loop_guard`: see [Loop guard](#loop-guard).
- `return_progress: true` with `stream`: chunks with `prompt_progress` (`total`, `cache`, `processed`,
  `time_ms`) while the prompt is read.
- `draft`: `false` disables the n-gram lookup for that request.

Sampling defaults come from the GGUF's `general.sampling.*` keys when present (otherwise temperature 1.0,
top-p 1.0, top-k off).

## Multi-model router (Qwen4 + Muse Glimmer)

`router/` adds one OpenAI-compatible endpoint that can route to this Qwen4 server and to the
Project-Muse server without changing either engine. The model registry lives in
`router/router_models.json` (`qwen4` and `museglimmer`), and `router/neo_router.py` is a pure
standard-library proxy in manual mode; `auto_swap` is off by default. With `--auto-swap`, a request
for the other model waits for in-flight requests, then stops the old service and starts the new one
(request-driven, never idle-driven). The router is optional and additive: the production
`neo-server` argv, engine and port 8080 stay unchanged.

See [`router/README.md`](router/README.md) for endpoints, model aliases, manual vs auto-swap behavior,
the systemd unit and tests. Qwen4 and Muse are still served by separate engines (the Muse engine
source is in [`models/museglimmer/`](models/museglimmer/README.md)); only the API/queue/lifecycle
layer is shared.

## Muse Glimmer engine

The Project-Muse C++/CUDA engine for Muse Glimmer 1.5 is vendored under
[`models/museglimmer/`](models/museglimmer/README.md), with its OpenAI server, tokenizer helper and
reference tools. It is a separate architecture from Qwen4: its own GGUF loader, Q4_K kernels,
KV/FWHT path, DFlash2 drafter and `muse_probe serve` daemon. It does not link ggml or llama.cpp for
inference (only the tokenizer helper uses llama.cpp's vocabulary library).

Build it from the repository with `models/museglimmer/build.sh` (CUDA 12.8, sm_60, clang++/g++ as
the original Project-Muse build). The server runs through
[`deploy/muse-server.service`](deploy/muse-server.service) using the in-repo binary and
`models/museglimmer/server/muse_http.py`. The model files stay external under `/opt/muse-models/`.
The router in `router/` treats this in-repo Muse server as its `museglimmer` backend.

## Context, KV and memory

The homelab runs `--ctx 294912` with KV q8_0. The KV is kept on the cards: at 20/20 it is 1.60 GB per card.
The split build was measured at that context; the server accepts larger values, but the numbers here are for
294,912.

The model weights are 19.56 GB in total, split 9.59 GB / 9.97 GB across the cards at 20/20, plus 1.60 GB of
KV on each. The vision tower adds about 1.2 GB on card 0 when used. At 20/20 and context 294,912 the measured
free VRAM was 4,487 MiB on GPU0 and 4,125 MiB on GPU1.

The 41 GB n-gram table and the 11.5 GB PLE table stay out of VRAM. `SOLO_NGRAM=ssd` (the homelab setting)
leaves them on the SSD and reads the rows needed per token/chunk; `ram` keeps them in system memory when the
host has enough. On the 12 GB homelab CT the page cache does not retain the PLE table: measured ~1.4 ms per
token in decode and 80-900 ms per short prefill chunk. A thread pool for the page faults was tried and
reverted (no measurable gain, more variance).

Decode is launch-latency-bound, not bandwidth-bound: a MoE token reads about 1.8 GB of weights, which would be
about 1.2 ms at 1.46 TB/s, but the ~1000 small matvec launches per token take ~15.6 ms. That is why the
speculative/drafting work attacked the number of passes rather than the bytes.

## Numerics

- Weights are used as stored; dequantization matches llama.cpp for the types in the model (including IQ4_NL
  for the PLE table). K/V cache is q8_0, as required by the operator; never q4_0/q5.
- Single-token decode, experts, attention and GDN state use fp32 activations and fp32 accumulation.
- Prompt reading uses half2 GEMMs after quality gates; `SOLO_GEMM_H2=0` restores fp32. The half2
  decomposition self-check can be turned off separately with `SOLO_GEMM_H2_CHECK=0`.
- A q8_1 activation-rounding helper (`q8_round`) exists as a test knob to emulate llama.cpp's
  `mul_mat_vec_q` activation precision.
- The bf16 row conversion was fixed to convert the stored half values correctly (it used to be a raw bit
  shift).
- The measured pinned-corpus PPL is unchanged at 5.5632; the speculative path is bit-identical to serial
  decode. See [docs/SPLIT.md](docs/SPLIT.md) for the PPL and quality gates.

## Sampling

- Temperature > 0: Gumbel-max over the kept tokens, noise in fp64 from 52 random bits, an exact sample of the
  softmax.
- Draft checking samples every window row with the same sampler (sample-and-match): a drafted token is kept
  only when it equals the token sampled for its position.

## Loop guard

Server and sampler side, on the request's generated tokens only (the prompt never counts). The detector looks
for three or more verbatim copies of a recent span (3-gram index, within 4K tokens). Modes:

- `off`: nothing runs, the plain engine;
- `report`: `loop_detected` and `loop_stats` in the response, output unchanged;
- `nudge` (default): after a detection, a DRY-style penalty on the token that would extend the loop; with
  `escalate` (default 8192), a loop still going that many tokens after detection ends the reasoning block (or
  stops the answer with `finish_reason: "loop"` outside reasoning);
- `end_reasoning`: inside reasoning, emit `</think>` at detection and let the model answer; outside, stop;
- `stop`: end with `finish_reason: "loop"`.

Text that is asked to repeat verbatim is flagged after ~22 copies; send `"loop_guard": "off"` for such
requests. Speed benchmarks run with the guard off. With drafting, the guard state is computed from the token
history at every position, verify rows included.

## Environment switches

The switches that matter for this fork:

| switch | default | what |
| --- | --- | --- |
| `SOLO_SPLIT_PIPE` | `1` | cross-card speculative pipeline; `0` disables it |
| `SOLO_SPLIT_LOOKUP` | `1` | n-gram lookup drafting on the split path; `0` disables it |
| `SOLO_SPLIT_MTP` | `0` | load the MTP block on the last stage (opt-in; no net gain measured) |
| `SOLO_TIMING_LOG` | `1` | per-request timing line in the journal; `0` disables it |
| `SOLO_NGRAM` | `ram` | `ssd` leaves the n-gram/PLE tables on the drive; the homelab unit sets `ssd` |
| `SOLO_GEMM_H2` | `1` | half2 prompt GEMM; `0` restores fp32 (the homelab unit sets `0`) |
| `SOLO_GEMM_H2_CHECK` | inherits `SOLO_GEMM_H2` | half2 decomposition self-check at load; `0` disables only the check |
| `SOLO_IMAGE_MAX_TOKENS` | `1024` | image token budget (sets the max resolution of large images) |
| `SOLO_MMPROJ` | unset | explicit mmproj path; otherwise the first `mmproj*.gguf` next to the model |
| `SOLO_BATCH` | unset | prompt tokens per forward call (same as `--batch`) |
| `SOLO_LOOP_GUARD` | `nudge` | server default for the loop guard |
| `SOLO_LOOP_ESCALATE` | `8192` | nudge: tokens before a detected loop ends the reasoning |
| `SOLO_HALF2` | `1` | half2 verify windows of 2-16 tokens; `0` restores fp32 |
| `SOLO_GEMM_MIN` | `17` | GEMM vs matvec threshold in prompt reading (see the short-prefill experiment) |
| `SOLO_PROF`, `SOLO_VTIME`, `SOLO_DBG_PIPE` | unset | diagnostic timers (forward profile, vision phases, pipeline steps) |

The upstream single-card switches (`SOLO_*` for GEMM tiles, attention, indexer, MTP and the loop guard) still
exist in the engine; `engine/build/solo_cli` runs it without the server.

## Repository layout

| path | what |
| --- | --- |
| `engine/src/` | the engine: GGUF loader, kernels, forward pass, layer split (`split_api.cpp`), vision (`vision.cu`), drafting, sampling, C API (`libsolo_api.so`) |
| `engine/tests/`, `engine/tools/` | kernel tests and microbenchmarks; `solo_cli`; `solo_split`; `test_vision`; `dump_img_embd` |
| `engine/third_party/ggml/` | ggml's `ggml-common.h` (block layouts and grid tables), MIT |
| `engine/data/` | the MTP draft vocabulary |
| `server/solo_server.py` | the OpenAI-compatible server, including the two-card split, vision, image cache and request timing |
| `server/vision_pre.py` | Pillow-compatible bicubic preprocess and image token sizing |
| `server/tool_calls.py`, `server/serving.py` | tool-call parsing and request/stream helpers |
| `deploy/neo-server.service` | the homelab systemd unit (copy of `/etc/systemd/system/neo-server.service`) |
| `models/museglimmer/` | in-repo Project-Muse engine (C++/CUDA), OpenAI server, tokenizer helper and reference tools |
| `router/` | multi-model OpenAI router (Qwen4 + Project-Muse): model registry, queue and optional service swap |
| `deploy/neo-router.service` | disabled-by-default systemd unit for the router |
| `deploy/muse-server.service` | Muse server unit pointing at the in-repo engine (installed 2026-12-28; legacy unit backed up) |
| `deploy/muse-on.sh`, `deploy/muse-off.sh` | manual Qwen4/Muse swap scripts |
| `bench/split/` | standalone harnesses that link `libsolo_api` (split decode/draft and prefill) |
| `docs/SPLIT.md` | layer-split measurements, experiment history and negative results |
| `docs/VISION-PORT.md` | vision contract, validation, optimization history and production measurements |
| `docs/UNITY-PLAN.md` | the upstream multi-card/server design |
| `neo`, `setup/`, `release/` | upstream setup/update tooling for the single-card/multi-card path |
| `bench/` | upstream speed, perplexity and quality scripts, texts, corpus and results |

## Benchmark harnesses

`bench/split/test_split_draft.cpp` and `bench/split/bench_prefill.cpp` are standalone C++ harnesses that call
the `solo_split_*` C API directly. They link `libsolo_api`:

```bash
g++ -O2 -std=c++17 bench/split/test_split_draft.cpp \
  -Lengine/build -lsolo_api -Wl,-rpath,"$PWD/engine/build" -o bench/split/test_split_draft
g++ -O2 -std=c++17 bench/split/bench_prefill.cpp \
  -Lengine/build -lsolo_api -Wl,-rpath,"$PWD/engine/build" -o bench/split/bench_prefill
```

Usage:

```bash
SPLIT=20 ./bench/split/test_split_draft MODEL.gguf IDS.txt 200 200 1 out.ids
SPLIT=20 ./bench/split/bench_prefill MODEL.gguf IDS.txt
```

`IDS.txt` is a text file of token ids (one per line); both harnesses use seed 42 and greedy decoding.
`test_split_draft` takes `PROMPT_N GEN_N DRAFT(0/1) [OUT.ids]`, verifies that drafting returns the same ids
and prints prefill/decode speed and draft statistics. `bench_prefill` sweeps chunk sizes 26, 64, 128, 256,
512, 1024 and 2048. `SPLIT` selects the layer-split boundary (17 if unset).

## Credits

- [JahadTK](https://github.com/JahadTK) — Project Neo 0.5.0, the engine, server and original measurements; this
  fork keeps the original commit history and MIT copyright notice.
- [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) — the GGUF format and the quantization formats
  Project Neo reads, and the reference it is checked against. One header, `ggml-common.h`, is borrowed for the
  block layouts and grid tables (MIT, attributed in `engine/third_party/ggml/` and `THIRD_PARTY.md`).
- [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) — the GSQ-RCO quantization and the upstream IQ3_XXS reference file.
- [Qwen](https://huggingface.co/Qwen) — the Qwen4-35B-A3B model.
- [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100) — `bench.py`, used by the upstream speed
  measurements.
- The r/P100Users community, for the name.

## Licence

MIT, see [LICENSE](LICENSE). The original copyright notice stays; this fork adds changes under the same
licence. The ready-made engine contains NVIDIA's CUDA runtime, which stays under NVIDIA's terms
(`release/NOTICE.txt`). Third-party material is listed in `THIRD_PARTY.md`.
