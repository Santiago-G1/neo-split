# Vision port to Project-Neo — mmproj qwen3vl_merger

> Translator's note: translated from the original Spanish notes. Paths, code blocks and measurements are kept as recorded.

Status: **implemented and in production** (2026-12-14). Neo encodes 768² images in **0.687 s** on
GPU0 (mean of 3, best of 3) and injects them into the prefill; the oracle (`libmtmd` from `/opt`) validates the
contract. What follows separates **measured** (command + date), **inferred** (arithmetic) and **source**
(llama.cpp file).

---

## 1. The projector's real contract (corrects the 2026-12-14 specification)

Read from the GGUF (`/root/neo/vision/gguf_dump.py`) and from the mtmd code. The four corrections
marked with ⚠ are the ones that change the result:

| key / tensor | value |
|---|---|
| `clip.projector_type` | `qwen3vl_merger` |
| blocks / embedding / FFN | 27 / 1152 / 4304 |
| heads | 16 (d_head = 72) |
| patch / merge | 16 / 2 (`spatial_merge_size`) |
| `projection_dim` | 2048 |
| `clip.use_gelu` | True → `ggml_gelu` (**tanh**, not erf) |
| eps | 1e-6 |
| `image_mean` / `image_std` | 0.5 / 0.5 (all three channels) |
| `clip.vision.attention.layer_norm_epsilon` | 1e-6 |
| ⚠ `clip.vision.is_deepstack_layers` | **27 × `False`**: there is no deepstack. No `v.deepstack.*` tensor exists, and the loader (mtmd-model.cpp:1538) only looks for them by block index. The graph's deepstack path stays inactive. |
| ⚠ resize | `RESIZE_ALGO_BICUBIC` (mtmd-model.cpp:661), **not bilinear**; Pillow-compatible, with 22-bit fixed-point weights |
| ⚠ patch embed | `build_inp_temporal_merge` **sums two convolutions**: `conv(v.patch_embd.weight) + conv(v.patch_embd.weight.1)` + `v.patch_embd.bias` |
| ⚠ FFN | **has biases**: all 27 blocks carry `ffn_up.bias` and `ffn_down.bias` (F32) |
| position | `v.position_embd.weight` [1152, 2304] (48×48 grid) is added **and** attention also uses 2D M-RoPE |
| mask | none: **bidirectional** attention over the 2304 positions |
| scale | `1/sqrt(72)` |
| vision RoPE | `GGML_ROPE_TYPE_VISION`, n_dims = d_head/2 = 36, base 10000: pairs `(i, i+36)`; `y` for `i < 18`, `x` for `i >= 18`, `theta_i = 10000^(-2*(i mod 18)/36)` |
| merger | 4 consecutive rows → one 4608 token: `mm.0` [4608,4608] + bias → GELU → `mm.2` [2048,4608] + bias |

No `v.pre_ln`, no `class_embedding`, no `norm_embd`. F16 weights (112), F32 norms and biases (222).
File: 899,283,200 B; 334 tensors.

### Sequence order (verified with real ggml, not inferred)

`ggml` applies the graph's "spatial merge" as a chain `permute → cont_4d → reshape_4d →
permute → cont_3d` that **reorders the rows** (it does not mix channels). The exact map, checked by
reproducing the chain with `ggml` (`/root/neo/vision/test_perm.cpp`, output `p=0→(0,0) 1→(1,0)
2→(0,1) 3→(1,1)`, 0 rows with more than one source patch) is

```
p = (dx + 2*dy) + 4*(i + (nx/2)*z)      dx = x&1, dy = y&1, i = x>>1, z = y>>1
```

that is, a larger 2×2 block, and inside the block `q = dx + 2*dy`. The merger concatenates the 4 consecutive rows
in that same order (channel `q*1152 + c`). Any other convention (e.g. `q = dy*2+dx`)
produces uncorrelated embeddings (measured: cos ≈ 0.05).

---

## 2. Preprocess (`server/vision_pre.py`)

1. `smart_resize(w, h, factor = 32, min_pixels, max_pixels)` copied from
   `mtmd_image_preprocessor_qwen3vl::smart_resize`: `std::nearbyint` (round to even) and `beta` with
   area; the result is a multiple of 32 per side.
2. **Bicubic** resize compatible with Pillow: support 2.0, `a = -0.5`, coefficients normalized per
   output pixel in 22-bit fixed point, two passes (H and V) with **uint8 between passes** —
   `img_tool::resize_pillow` (mtmd-image.cpp:210). It was implemented in numpy (`resize_bicubic`) and
   **PIL was checked to give exactly the same pixels** (0 of 1,081,344 different at 700×500), so
   the server uses Pillow's C path: 206 ms → **12 ms** per image.
3. `x = (u8/255 − 0.5)/0.5` in float32 and planar layout `[3][ny][nx]` (the channel is the slow axis,
   like mtmd's `inp_raw`).
4. Neo's default limits: 8…1024 image tokens (`SOLO_IMAGE_MAX_TOKENS`), i.e. 1M pixels
   maximum; mtmd uses 8…4096 for qwen3vl and llama-server 128…1024.

Verification: with a 700×500 image (resized to 704×512, 44×32 grid, 352 tokens) the
numpy reference gives **rel 9.96e-4** against the oracle, which validates the resize, the normalization and the
bilinear interpolation (`align_corners`) of the 48×48 position grid. The variant with the interpolation axes
swapped gives rel 0.615: discarded.

---

## 3. Forward (`engine/src/vision.cu`)

```
patchify (bloque-mayor) → GEMM 768→1152 (peso f32, W0+W1) + bias + pos(48×48) →
27 × [ LN1 → qkv 3456 (+bias) → M-RoPE 2D en q y k → atención completa → out (+bias) → +residual
       LN2 → up 4304 (+bias) → GELU tanh → down 1152 (+bias) → +residual ] →
post_ln → [576][4608] → mm.0 (+bias, GELU) → mm.2 (+bias) → [576][2048]
```

- Everything in float32 with F16 weights read through shared memory (f32 accumulation), like the
  oracle's F16 `vec_dot`.
- Custom GEMM `k_gemm_nt` (A [M][K] f32, W [N][K] f16, C [M][N] f32): 128×128×16 tiles, 256 threads,
  8×8 per thread, 106 registers, 16.9 KB shared → 2 blocks/SM. `k_gemm_nn` variant for `P·V`.
- Attention: `S = Q·Kᵀ` (per-head GEMM, all 16 heads in `blockIdx.z`), row softmax and
  `O = S·V`, with a score buffer of ≤192 MB (query blocks of 1280).
- M-RoPE in one kernel per (token, head).
- Preprocessing lives in the server; the engine receives `[3][ny][nx]` float32 already normalized.

---

## 4. Injection into the prefill

`Model::set_image(pos0, n_tok, rows)` uploads the rows to the device and `body()` copies them over `x0`
(the embedding rows) **before the first `hc_init`**, only for the positions of the chunk that
covers `[pos0, pos0+n)`; the registration is cleared when that chunk ends and disables graph capture
while active. The rest of the engine is unchanged: `skip_embed`/`x0 = mixed` stay the same.

C API (two-card split, which is what runs in production):

```c
int  solo_split_vision_open(void* h, const char* mmproj);      // carga el proyector en la tarjeta 0
int  solo_split_vision_tokens(void* h, int nx, int ny);        // 576 para 768²
int  solo_split_vision_encode(void* h, const float* planar, int nx, int ny, float* rows);
void solo_split_set_image(void* h, int pos0, int n_tok, const float* rows);
void solo_split_clear_image(void* h);
```

Server (`server/solo_server.py`): detects `image_url`/`image` in the messages (only `data:` URL,
base64), preprocesses, encodes with the engine and replaces **the `<|image_pad|>` token (id 248056,
`qwen4exp.ple.image_token_id`)** with `n_tok` copies at the same place in the prompt. The GGUF
template already emits `<|vision_start|><|image_pad|><|vision_end|>`. The projector is loaded at startup
(`SOLO_MMPROJ` or the first `mmproj*.gguf` next to the model); if it fails, the server continues without vision.
Up to **4 images per request** (the engine stores 4 row ranges and the server expands each marker in
order; a fifth returns 400). Only with `--layer-split`.

---

## 5. Oracle

`/root/neo/vision/dump_img_embd.cpp` (copy in `engine/tools/`), linked against
`/opt/llama.cpp/build/bin/libmtmd.so` (read-only):

```bash
g++ -O2 -std=c++17 dump_img_embd.cpp -I/opt/llama.cpp/include -I/opt/llama.cpp/ggml/include \
    -I/opt/llama.cpp/tools/mtmd -L/opt/llama.cpp/build/bin -lmtmd -lllama -lggml-base \
    -Wl,-rpath,/opt/llama.cpp/build/bin -o dump_img_embd
./dump_img_embd --llm <LLM.gguf> --mmproj <mmproj-F16.gguf> --image img.png --out emb.bin \
    --raw-out img.rgb [--dump-dir DIR --dump-names tensores]
```

It loads the LLM with `vocab_only = true` (it only needs the tokenizer and `n_embd_inp`; it does not touch the 32 GB
of weights) and uses the CPU for the ViT (4 threads, ~27 s per image). `--dump-names` hooks
`ggml_backend_sched` (`cb_eval`) and dumps intermediate tensors by name: it served to fix the sequence
order and the patch-embed. **Measured warning**: the intermediate-tensor taps of the *merger*
(`ffn_up`, `ffn_gelu`) are not reliable (they do not even reproduce the oracle's own output, rel 2.4); those of
`inp_pos_emb` and `layer_out-*` are (rel 1.5e-4 and 2.4e-4).

---

## 6. Validation (measured 2026-12-14, rainbow 768² and 700×500 image)

| step | quantity | result |
|---|---|---|
| oracle | shape / finiteness | 576×2048, 1,179,648 finite values, min −1.516 max 1.386 |
| M2 numpy vs oracle (exact float32) | relative Frobenius error | **8.88e-3** |
| M2 with im2col in f16 (like the oracle) | rel | 1.62e-3 |
| M2 with f16 im2col **and** GELU with f16 table (the oracle's two approximations) | rel | **8.97e-4** ✓ criterion <1e-3 |
| M3 CUDA vs M2 | Frobenius rel | **1.82e-5** (worst row 1.4e-4) ✓ criterion <1e-3 |
| M3 CUDA vs oracle | rel | 8.88e-3 (identical to M2: the residual is the oracle's) |
| alternative order (`q = 2dx+dy` / no blocks) | cos | 0.05 → discarded |
| position interpolation with swapped axes | rel | 0.615 → discarded |

Cause of the M2↔oracle residual, measured piece by piece: the oracle builds the convolution's `im2col`
in **f16** (`ggml_conv_2d` forces F16 if the weight is not BF16) and its CPU GELU goes through an **f16
table** (`ggml_vec_gelu_f32`, vec.h:1036). With both imitated the reference drops to 8.97e-4; with
neither, 8.88e-3. It is not a port error.

---

## 7. Performance (measured 2026-12-14, GPU0 P100, Neo in production using 10.1 GB and idle
during the measurement except where indicated; 41 °C at start)

768² image → 576 tokens. `SOLO_VTIME=1` gives the breakdown by phase:

| phase | ms | note |
|---|---|---|
| patchify + patch-embed + pos | 1 | 4.1 GFLOP |
| qkv (27×) | 80 | 494 GFLOP → 6.2 TFLOPS |
| full attention (QK + softmax + PV + out) | 243 | QK 83 · softmax 47 · PV 71 · out ~42 |
| FFN up/GELU/down (27×) | 191 | 1,231 GFLOP → 6.4 TFLOPS |
| merger | 7 | 35 GFLOP |
| **total** | **522** | 2.59 TFLOP → 5.0 TFLOPS average |

- **Measured thermal drift**: the encode does not move with temperature — 0.563 s cold (GPU0 42 °C), 0.566 s
  after 12 image requests (46/48 °C) and 0.562 s after cooling, with the SM clock pinned at 1328 MHz
  at all three points (measured with the 562 ms binary; prefetch does not change the conclusion). It is a 0.5 % spread, not the ~2 % of the llama.cpp path (which is sensitive to bandwidth):
  these figures do not need thermal correction.
- M3 acceptance criterion: **≤0.6 s**. Measured **0.520 s** (best of 5, ABBA against the previous binary:
  0.518/0.520/0.521/0.521 vs 0.560/0.561): **met with 13 % margin**, and in production the
  server log gives 523 ms for 768² and 285 ms for 704×512.
- VRAM added on GPU0: **≈1.2 GB** with a 768² image (0.88 GB of F16 weights + 0.19 GB of scores +
  ~0.12 GB of activations). With the 1024-image-token cap the worst case is ~1.5 GB.
- Server preprocessing (PIL + numpy): **11 ms** for 768² (measured inside the server; 25 ms in
  a separate process with PIL startup).
- Decode is unchanged: the image only touches the prefill.

Optimization history (same image, same base binary):

| change | ms |
|---|---|
| first version (hand-fused attention, 64×64×32 tiles) | 2,153 |
| 128×128×32 tiles | 1,838 |
| attention as two GEMMs + softmax (instead of the fused kernel) | 1,602 |
| attention heads in `blockIdx.z` | 801 |
| BK = 16 (2 blocks/SM) | 687 |
| BN = 64 (4 columns/thread → 2-3 blocks/SM) in all GEMMs | 641 |
| softmax normalization folded into the PV epilogue | 626 |
| PV with a 72-column tile (`k_pv72`, 288 threads, float4 loads) | 562 |
| GEMM with **register prefetch** (`k_gemm_q`: the next tile is requested before consuming the current one, so global latency overlaps with the FMAs; −11 % in qkv and FFN) | 529 |
| prefetch in PV and QK (with heads in `grid.z`) | **520** |
| tried and discarded: double ping-pong buffering (1 barrier/tile instead of 2) | 527 |
| tried and discarded: row max fused into the QK epilogue (`atomicMax`) | 532 |
| tried and discarded: QK kernel with exact K = 72 (24 tile) | 84 ms and incorrect values |

Tried and **discarded** (measured): BK = 32 in the QK GEMM (101 ms vs 86); `k_pv72` with scalar
A loads (140 ms, worse than the generic GEMM's 122); BN = 128 tile in QK (122 ms vs 86);
BK = 32 in the weight GEMMs (210 vs 214 ms for FFN, 0.7 %, below the 1.5 % threshold; kept
as `SOLO_VBK`, default 16); 64×128 tile with 8×8 block and 128 threads, 4:1 FMA/LDS (qkv 88.6 and
FFN 229.7 ms: the weight traffic, re-read M/64 times, eats the improvement; kept as `SOLO_VG2`,
default 0); double ping-pong buffering in the GEMM (one barrier per tile: 527 vs 520, the extra index and
the double shared memory cost more than the barrier saves); row max fused into the QK epilogue
to save one softmax pass (softmax drops from 47 to 35 ms, but registers drop from 106 to 84, the
kernel goes to 3 blocks/SM and the weight GEMMs lose 25 ms: 532 vs 520, net negative; the
max computation stays in the softmax); QK kernel with a 24 tile for exact K = 72 (84 ms and incorrect
values: the 6 scalar W loads eat the 11 % it saved); K = 32 tile in the 72-column PV (112 ms vs 79: shared memory rises to 26.6 KB and
drops to 2 blocks/SM); single-pass softmax with a fixed shift (the measured scores range from −44.9 to
+54.6, so a constant shift can overflow or zero out an entire row: the
max pass stays).

**Split between the two cards (analyzed, not implemented):** splitting the ViT *layers* does not speed
anything up, because the computation is sequential (total time = sum, plus the handoff). Only a split by
*tokens* would release both cards, exchanging each layer's K and V over PCIe: 27 × 2 × 5.3 MB ≈ 570 MB
(~57 ms) to bring the encode down to ~340 ms (1.66×). It has not been done: it costs ~0.7 GB of VRAM on card
1, which is the tighter one (2.4 GB free), and 82 % of the latency of an image request is
LLM decode, not vision.

What remains (inferred, not measured): attention is still at ~2 useful TFLOPS in QK and PV; a flash-type kernel
that does not materialize `S` (21 MB per head) should bring the total to ~0.45 s. It has not been done: the
first version's fused-kernel attempt (1,452 ms) failed on occupancy (4 warps, 31 KB shared) and it has not
been retried with the lesson learned.

---

### Measured in production (2026-12-14 09:10, real request via 127.0.0.1:8080)

| quantity | value |
|---|---|
| image | rainbow 768×768 → **576 tokens** (612 with the text) |
| preprocess (server) | **12-13 ms** (768² and 704×512; 206 ms before using Pillow's resize) |
| ViT+merger encode (GPU0) | **523 ms** (server log; 520 ms best of 5 on the bench) |
| request prefill | 612 tokens in 1,800 ms → 340 tok/s (includes the 565 ms of the encode) |
| decode | 239 tokens at 64.4 tok/s |
| full request | 6.3 s |
| VRAM added | **+1,182 MiB** on GPU0 (10,101 → 11,283 MiB), 42 °C |
| response | *"The image is a colorful gradient background that smoothly blends hues of blue, magenta, green, and yellow toward a bright white center, with faint diagonal lines radiating outward from the middle."* |
| second image | `test_700x500.png` → 704×512, 352 tokens, preprocess 12 ms, encode 322 ms, describes the color rectangles and the gradient |
| text | "hola" in 0.93 s; PPL **identical** to the previous binary and to the historical log `neo_ppl30.log`: 5.5632 over 7,680 tokens in 480 chunks, re-measured with the **final deployed binary** (2026-12-14 09:44) |

### Tested limits (2026-12-14, against production)

Sweep of 9 odd cases through the real endpoint (`vision/stress_images.py`), two consecutive passes:

| case | size to the projector | tokens | encode | prompt |
|---|---|---|---|---|
| 16×16 noise | 96×96 (8-token floor) | 9 | ~70 ms | 41 |
| 1024×64 and 64×1024 stripes | as is | 64 | 71 ms | 96 |
| 512×512 gray | 512² | 256 | 214 ms | 288 |
| 300×300 RGBA | 288² | 81 | 96 ms | 113 |
| 600×400 JPEG | 608×384 | 228 | 244 ms | 260 |
| 4000×3000 | 1152×864 (1024-token cap) | 972 | 1,325 ms | 1,004 |
| 256×256 black / white | 256² | 64 | 96 ms | 96 |

- No case fails; all return a description and `prompt = image tokens + ~32 text`.
- GPU0 VRAM: 11,283 → 11,369 MiB after the 972-token case and **stable on the second pass**
  (buffers grow to the maximum seen and do not grow again: no leak).
- Small-image floor: ~70-96 ms, dominated by the FFN with small M (2.4 TFLOPS vs
  5.8 with 576 tokens, because the number of blocks does not fill the card). Not attacked: in absolute
  terms they are already 0.1 s.
- **Sustained** (`vision/test_soak.py`): 24 requests alternating 4 sizes, VRAM 11,283 → 11,321 MiB
  (Δ 38 MiB, it stabilizes: no leak) and latency scaling with tokens: 2.01 s (1024×768, 801 prompt),
  1.86 s (768², 609), 1.12 s (512², 289), 0.84 s (300×500, 177).
- Image tokens **do not** cost more per token in the prefill than text: 2.28 ms/token with 576
  image tokens vs 2.93 ms/token in a text-only prompt of the same order. The suspicion that the engine
  spent n-gram table reads at positions that are later overwritten is ruled out.
- **Several images in one request**: 2 images → 966 prompt tokens and the model distinguishes them ("There are
  two images… Image 1: A colorful gradient"); 3 images → 1,544 tokens; with a question that can only be answered
  by tying each image to its position ("which of the two has rectangles") it answers that the first (the rainbow)
  does not have them; 5 images → 400 `vision: at most 4 images per request, got 5`.
- Multi-turn conversation with the image in the first turn: turns 2 and 3 still see it (they describe
  the four corner colors and the white center), the encode is a `cache hit` and there is no error when
  injecting when the prefill starts after the image rows (the registration is cleared when the chunk covering them ends).

### Encoded-image cache (server)

The two-card split **does not reuse prefix**, so a conversation that keeps the image in
the history would re-encode it every turn. The server caches the rows by `sha256(bytes)` **and by `sha256(pixels)`** (LRU of 8 keys, ~5 MB each
row), so a client that re-saves the same image with another compression also hits (measured: original PNG
2.81 s → re-saved PNG 2.04 s, `cache hit (same pixels)`), and the responses are **identical**
with and without the cache (checked at temperature 0: same sentence). Measured: cold request 5.55 s; repeated with the same image 5.47 s and the log goes from
`encode 565 ms` to `cache hit, encode skipped`. In an N-turn conversation with the same image,
N×0.57 s are saved.

## 8. Integration and operation

- Production: `neo-server.service`, lib `engine/build/libsolo_api.so` (build `build-vision`),
  `SOLO_NGRAM=ssd`, `SOLO_GEMM_H2=0`, `--ctx 294912 --batch 2048 --layer-split 17`.
- The projector is loaded once at startup (≈0.9 GB on GPU0, +2 s startup) and **warmed up with a
  256×256 gray image** (82 ms, measured in the log: `vision warm-up 256x256 -> 64 rows in 82 ms`), so a
  broken projector is visible at startup and the first real request does not pay CUDA module loading.
- Rollback (copies in `/root/neo/vision/backups/`): `cp /root/neo/vision/backups/libsolo_api.so.bak-novision
  engine/build/libsolo_api.so && cp /root/neo/vision/backups/server_solo_server.py.bak-vision
  server/solo_server.py && cp /root/neo/vision/backups/server_tool_calls.py.bak-vision
  server/tool_calls.py && systemctl restart neo-server`. The original sources are in the same
  directory (`engine_src_model.cu.bak-vision`, `engine_src_model.h.bak-vision`,
  `engine_src_split_api.cpp.bak-vision`, `engine_CMakeLists.txt.bak-vision`).
- The patch remains **uncommitted**, as the operator requested.

---

## 9. Pending / risks

1. **0.687 s > 0.6 s**: the fused attention kernel is missing (above).
2. ~~One image per request~~: done 2026-12-14 (up to 4, see §4).
3. Only `--layer-split` (the single-card `Engine` path does not expose the vision API).
4. Preprocessing is Python; with PIL 13 and numpy 2.5 in `/root/neo/venv` it takes ~25 ms, but it is not
   overlapped with the encoding.
5. `SOLO_IMAGE_MAX_TOKENS=1024` raises the resolution of large images above what
   llama-server sees with `--image-min-tokens 128`; if the operator wants the same framing, set it to 128
   (fewer tokens, less VRAM, less detail in small text).

## 12. Production and connection to Hermes / Bifrost (2026-12-14)

**Neo serves text and images on the same endpoint** (`http://0.0.0.0:8080/v1`, OpenAI-compatible). Hermes' path
needs no configuration change: it already points here and the model is the same for both
modalities.

Wiring verified (read-only; no credentials printed):

| piece | state |
|---|---|
| `neo-server.service` | `active`, `enabled` (starts at boot), `--ctx 294912 --batch 2048 --layer-split 17 --no-mtp --no-lookup --no-key-on-network` |
| Neo `/v1/models` | returns `qwen4-35b-a3b` |
| Neo with Hermes' ids | `Qwen4-35B-A3B-UD-IQ4_XS` and `local/Qwen4-35B-A3B-Uncensored-IQ4_XS` → **200** (the server accepts any id: there is a single loaded model) |
| Bifrost (4000) | provider `local` → `http://192.168.10.26:8080`; provider key with `models_json=["*"]` |
| Bifrost → virtual keys | `vk-agent` (hermes-agent) with `allowed_models = ["Qwen4-35B-A3B-UD-IQ4_XS","Qwen4-35B-A3B-Uncensored-IQ4_XS"]`, active |
| Hermes (9119) | `model.provider: bifrost`, `base_url: http://bifrost:4000/v1`, `api_mode: chat_completions`, `key_env: BIFROST_API_KEY`; no separate vision model (the `vision` tool uses the same model) |

**The only thing pending, and it is a credentials issue, not a code one:** the `BIFROST_API_KEY` in
`/opt/docker/hermes/agent.env` (25 characters) **does not correspond to any Bifrost virtual key** (the ones in
the DB are 54); Bifrost rejects it with `access not found. The provided credential does not exist or has been
revoked`. In addition, the running Hermes process does not carry that variable in its environment, so the effective key
comes from somewhere else. To close the end-to-end test, put the value of `vk-agent` (Bifrost dashboard →
Governance → Virtual Keys → hermes-agent) in that file —or re-render it from the Ansible vault— and
restart the container. Neither the Bifrost DB nor any credential has been touched.

It was also verified that **image tokens do not penalize the prefill**: 2.28 ms/token with 576 image tokens against
2.93 ms/token in a text-only prompt of the same order.
