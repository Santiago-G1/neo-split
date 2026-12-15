# Neo layer split — how to use it and what was measured

> Translator's note: translated from the original Spanish notes. Paths, code blocks and measurements are kept as recorded.

**Date:** 2026-12-13 · **Model:** SC117 abliterated UD-IQ4_XS + PLE IQ4_NL · **2× P100 16 GB**

## Starting

```bash
/root/neo/run-split-server.sh            # 127.0.0.1:8094, ctx 294912, split 17/23
PORT=8095 CTX=262144 /root/neo/run-split-server.sh
```

It needs `/root/neo/venv` with `jinja2`, `tokenizers` and `numpy`. The script sets
`SOLO_NGRAM=ssd` and `SOLO_GEMM_H2=0` (the tested values).

Production (`llama-server`, port 8080) is **not touched**; the split is a separate process.

## Tested configuration

| | |
|---|---|
| Split | **17/23** (layers 0-16 on GPU0, 17-39 + head on GPU1) |
| Batch | 2048 (4096 is worse: 524 vs 748 t/s) |
| KV | q8_0, ctx 294,912 |
| Prefill | 2-stage pipeline (thread A + B, two pinned buffers) |
| Prefix | append-only reuse (second turn: 39/57 tokens) |

## Numbers (measured)

| Axis | Neo 2 cards | Production llama.cpp |
|---|---:|---:|
| Decode 0 / 16k / 71.5k | 64.4 / 64.9 / 61.4 t/s | 52.8 / 43.9 / ~40 |
| Prefill 71.5k | **748 t/s** | 711 |
| Short-prompt prefill (2.3k) | ~480 t/s | 723 |
| VRAM | 9.44 GB + 13.33 GB | 14.3 + 15.3 GB |
| Prose PPL (30×512) | 9.93 | 8.78 |
| Pinned-corpus PPL | 5.57 | 4.47 |

## Limitations

- No MTP, no draft, no parking/handover; one request at a time.
- Short-prompt prefill is below llama.cpp (the layer split does not split inside the chunk).
- Quality: on par in prose (KL 0.04 nats), worse on URLs/tables/code.
- No vision (production keeps it).

## Files

- Engine patch: `/root/neo/layersplit.patch` (uncommitted).
- Reports: `INFORME-FASE-0.md`, `INFORME-FASE-2*.md`, `INFORME-PPL-2.md`,
  `INFORME-CALIDAD-3..6.md`, `INFORME-NEO.md`.
- Tools: `ref_logits`, `ref_tokenize`, `ref_ppl`, `solo_split --dump`.

## Speculative draft on the split path (Dec 14)

Decode without draft: 64-66 t/s. Bandwidth ceiling: 19.56 GB of weights per token / 1.46 TB/s (two P100) ≈ 74 t/s;
with 64-66 t/s it already uses ~87 % of the ceiling, so the only thing that breaks it is validating several tokens per pass.

- **N-gram lookup** (3 tokens, index over `seq`, adaptive K with the cost table and the observed acceptance; the same
  model used by the single-card `Generator`): on by default in the split
  (`SOLO_SPLIT_LOOKUP=0` turns it off; `"draft": false` in the request too). Batch verification of `last + K`
  tokens in both stages with `forward(..., deferred)` + `commit(n)` on both cards; the accepted prefix is
  committed and the K/V rows written in excess are overwritten in the next step.
  Measured (greedy, corpus prompt 200 + 200 generated, GPU0 idle, Dec 14): **67.2 → 83.6 t/s (+24 %)**, 110 steps
  for 200 tokens, 112 drafts / 89 accepted. With short instruction prompts there are no 3-gram matches
  (no gain). On the `verify_prod` image request: 200 tokens in 186 steps, draft 19/14.
  PPL does not move: the PPL calculation does not go through `solo_split_step`; greedy text can only differ on
  fp32 ties (verify uses the GEMM T>1 path and the single step matvec T=1; same case as the already-accepted
  chunking: group 1 5.5597 vs group 32 5.5632).
- **MTP on the split path** (`SOLO_SPLIT_MTP=1`, off by default): stage B loads the MTP block (blk.40;
  +0.6 GB of VRAM on GPU1). It works after fixing `mtp_forward`, which read the embedding table as fixed BF16
  (`tokens[t]*E*2`); in this model it is quantized and now uses `row_bytes` + `dequant_row_bf16` like the forward.
  Measured: 58 % acceptance, 126 steps for 200 tokens, **66.2 vs 67.1 t/s**: the draft (MTP block + 32k-row
  head) costs almost what it saves. No net gain; it stays off.
- **Stop token**: `solo_split_step` now returns the stop token (EOG or marker) to the server instead of
  swallowing it; the server classifies it (`finish_reason` = `stop` / `tool_calls`). Before, every natural response
  ended as `length` (Hermes: "reply cut short").
- **Per-request log** (`SOLO_TIMING_LOG=0` turns it off): `solo: prompt N in X ms (Y t/s), out N in X ms
  (Z t/s), draft A/B`.

## Where decode goes (profile, Dec 14, second block)

Profile of `forward` by markers (`SOLO_PROF=1`, T=1, stage A = 17 layers): **5.93 ms/token** split into
experts 22.6 % · hc_pre 22.9 % · GDN (in_mm+core+out_mm) 29.2 % · router 6.9 % · attention (a_qkv+a_attend+attn)
~13.5 % · rest 4 %. Stage B (23 layers) adds ~8-9 ms → 14-15 ms/token (64-66 t/s).

Note: decode is **not** at the bandwidth ceiling. Per token a MoE reads only the 8 active experts
(~0.57 GB) plus the dense part (~1.3 GB) ≈ 1.8 GB → at 1.46 TB/s that would be ~1.2 ms; we measure 15.6 ms. The
latency of ~1000 small matvec kernels per token dominates (and that is why "flat" CUDA graphs already measured faster
than captured ones). The only big lever left is fusing/reducing launches (or the cross-card pipeline with
speculation: A(draft i+1) overlapped with B(i)).

## PLE from disk (measured, not adopted)

With `SOLO_NGRAM=ssd` the PLE table (11.5 GB) is mmap'ed with `MADV_RANDOM`; each token reads 16 random rows
(128 values each). Measured (`SOLO_DBG_EMBED=1`): **~1.4 ms/token in decode** and **80-900 ms per short prefill
chunk** (depending on the page cache). On the CT (12 GB of RAM, 11.5 GB table) the page cache does not keep it.
A thread pool was tried to parallelize the page faults of the 16 rows: no measurable gain and more variance
(reverted, backup `model.cu.bak-plepar-20261214`).

## GEMM vs matvec threshold in short prefill (measured, not adopted)

`SOLO_GEMM_MIN` decides the path for T≥N. With `SOLO_GEMM_MIN=65` (T≤64 by matvec): T=26: 379-442 ms →
205-331 ms (−35 %), T=64: 451-455 ms → 407 ms (−10 %), T≥128 unchanged (ABBA, 2 rounds). But standard PPL
(`--ppl-chunk 512 --ppl-max 30 --ppl-group 32`, T=32 per forward) goes from **5.5632 to 5.5827** (the multi-column
matvec uses half2). With `SOLO_HALF2=0` PPL returns to **5.5615** but it only wins at T≈26-40 and loses at
T=64 (577 vs 450 ms). Hermes suffixes are 40-400 tokens → marginal benefit; the operator default (17) was left.

## Cross-card speculative pipeline (Dec 14, active)

The split path is sequential per token: A (17 layers, ~5.9 ms) and then B (23 layers, ~8.3 ms) ≈ 15.3 ms.
With the pipeline (on by default; `SOLO_SPLIT_PIPE=0` turns it off), while B processes token i, card A
computes the residual of a *guessed* token for the next position:

- B's residual is copied to a separate pinned buffer (`rbuf`, 32 KB) so A can reuse its `h_res`;
- before speculating, A's state (GDN conv+ssm, PLE hist, indexer ring, logits) is saved in VRAM
  with `save_state_dev` (D2D, 29.9 MB); if the guess fails, the next step does `load_state_dev` (0.1 ms)
  and repeats A with the real token. A failure only costs the rollback: A's speculative forward ran in its
  idle time;
- the guess comes from the 3-gram lookup; if there is no match, from the last repeated 2-gram;
- the output is **bit-identical** to the path without draft (T=1 forwards, the same as the serial path); ids
  verified equal.

Measured (greedy, corpus prompt 200 + 200 generated, 3 alternating ABBA rounds): **88.5 t/s with pipe**
(88.7 / 92.5 / 84.2; 150 drafts, 130 hits) vs **82.7 t/s with batch lookup** (82.5 / 83.6 / 82.2;
112 drafts, 89 hits) → **+6.9 %**; without draft 65-67 t/s. Step breakdown (`SOLO_DBG_PIPE=1`): HIT
8.47 ms (full B; A fits inside, join=0.00), MISS 0.1 + A(real) 5.7-12 (includes the host PLE load)
+ B 8.3 ms. PPL unchanged: the PPL calculation does not go through `solo_split_step` and the tokens are bit-identical.
In production (`verify_prod`): 768² image 5.99 s, 239 output tokens at 69.5 t/s with draft 85/61.

## 20/20 split and pipeline fallbacks (Dec 14, round 2)

With the pipeline, a hit step is max(A, B); with 17/23, B (23 layers) is the bottleneck (8.3 ms) and A
(5.9 ms) has 2.4 ms of slack. 20/20 split (`--layer-split 20` in the unit):
- decode (harness, pipe, 200+200, 2 rounds): 17/23 = 88.3 t/s (85.7 / 91.0); 18/22 = 94.6; 19/21 = 95.2;
  20/20 = 96.0-97.5 t/s (97.6 / 97.4) → **+10 % over 17/23**; 18-20 within noise.
- prefill: T=2048 4.63 s (20/20) vs 4.80 s (17/23), no regression.
- VRAM at ctx 294,912: GPU0 9.59 GB weights + 1.60 KV + vision, free 4487 MiB; GPU1 9.97 + 1.60, free 4125 MiB.
- unit backups: `/root/neo/vision/neo-server.service.bak-split17-20261214`.
- 1-gram fallback in the pipeline (if 3-grams and 2-grams fail, the follower of the last occurrence of the
  same token): 169 drafts / 138 hits vs 150 / 130; the gain is within noise (~1-2 %); a miss costs 0.1 ms of
  rollback.
- Production (`verify_prod`): 768² image 5.79 s, 239 tokens at **74.6 t/s**, draft 85/61 (72 %); "hola" text 0.91 s.
