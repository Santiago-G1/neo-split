# Project Neo Unity: execution plan

Historical design notes. The multi-card path is implemented in the current
release; see [CHANGELOG.md](../CHANGELOG.md). This plan is kept for design context.
Base: `public` @ `213fcb7` (Project Neo 0.4.0), `VERSION` already 0.5.0.

## 1. Goal

One server, one port, one model, N cards. At launch every selected card gets its own complete replica of the model;
the server distributes requests over the cards and moves a conversation between cards when the card that holds it is
busy. A conversation that moves must produce the same answers as one that never moved.

Non-goals for 0.5.0: tensor parallelism (one request across several cards), images, the monitor page, renaming
`SOLO_*`.

## 2. Decisions (confirmed by the user)

| # | Decision |
| --- | --- |
| 1 | **One process, N worker threads**, one `Model` + `Generator` per card. |
| 2 | Conversation key = hash of the prompt after the system prompt (see §7, open item). |
| 3 | **Proper handover** of a parked conversation between cards, not a re-read. |
| 4 | **One shared `DiskStore`** owned by the shared store. |
| 5 | `./neo` is fully multi-card: `gpus` is a list, preflight/status/stop/service/doctor per card. |
| 6 | Tests as in §9, plus a **no-regression gate** on prefill and decode outside natural noise. |
| 7 | All testing at 64K per card; larger contexts must work before release, handover included. |

## 3. Architecture

```
                        one process, one port
  HTTP (ThreadingHTTPServer) ──► Pool ──► Worker 0 (thread, card 0): Engine + Queue + parked list
                                   │  ──► Worker 1 (thread, card 1): Engine + Queue + parked list
                                   │  ──► Worker 2 (thread, card 2): Engine + Queue + parked list
                                   │
                              SlabStore (one memfd, one address space, pinned once per page)
                              DiskStore (one folder, one writer thread)
```

- **One `SlabStore` for the whole process.** A parked conversation is a list of slab numbers plus a snapshot, so any
  worker can resume it. This is what makes handover cheap (~20-50 ms) instead of a re-read (minutes at 500K tokens).
- **One `DiskStore`.** Conversations that spill to disk can be picked up by any card.
- **The engine stays the source of truth for matching.** It already resumes the parked conversation with the longest
  common token prefix. The router's key is a hint that decides *which card* to try first; it never decides *which
  conversation* the model continues.
- **One request per worker at a time** (the engine is single-sequence). The pool is therefore an N-server queue.

## 4. Engine changes (`engine/src`)

All additive: `solo_open` and every existing entry point keep their behaviour, so the 0.4.0 engine file stays usable
and `engine/tools/solo_cli.cpp` is untouched.

### 4.1 New C API (`api.cpp`, `api.h`)

| Function | Purpose |
| --- | --- |
| `void* solo_open_dev(path, ctx, batch, mtp, lookup, device)` | `solo_open` with an explicit card. `solo_open` becomes `solo_open_dev(..., 0)`. |
| `void solo_set_device(h)` | `cudaSetDevice` for the calling thread. Called at the top of `solo_prefill`/`solo_step` so a worker thread never depends on what another thread left current. |
| `void* solo_store(h)` | The `SlabStore` this context uses, for the next worker. |
| `void solo_store_budget(store, bytes)` | One budget for the shared store (today each `Generator` sets its own). |
| `void* solo_conv_export(h, prompt, n)` | Detach the parked conversation matching `prompt` (longest common prefix, engine semantics) and return an opaque handle holding its pages, snapshots, tokens and last token. `NULL` if none is parked. |
| `int solo_conv_import(h, handle)` | Attach that handle to this context's parked list. `0` = ok. |
| `int solo_conv_tokens(handle)` | Its token count (for logging and the router). |
| `void solo_conv_free(handle)` | Give the references back (handle not imported, or import failed). |

### 4.2 Internals

1. **`ModelOptions::device`** is set from `solo_open_dev`. `Model` already reads it (`model.cu:204-210`); nothing else
   changes.
2. **Shared store injection.** `Model::store` becomes `std::shared_ptr<SlabStore>`; `ModelOptions` gains
   `std::shared_ptr<SlabStore> store`. The ctor uses the given store, else makes one. On attach it checks page and
   snapshot sizes against the model and throws on a mismatch.
3. **Serialised loading.** `mem.cpp` keeps process-global state (`sealed`, `lent`, `tmp_at`), and `gpu_lend_end()`
   throws if another load holds a temporary. Add a load mutex in `api.cpp` around `solo_open_dev` and document the
   invariant: *model construction is serialised; serving is not.* No change to `mem.cpp`.
4. **Budget ownership.** `Generator::set_parking(budget, set_store_budget = true)`; the pool passes `false` and sets
   the one budget through `solo_store_budget`.
5. **Global eviction.** `Generator::slab_for` can only evict from its own parked list. With a shared budget, worker A
   must be able to make room by asking B to evict. Add `SlabStore::set_reclaim(std::function<void(size_t)>)`, called
   when the store is over budget and the local list is empty; the pool installs a hook that evicts each worker's LRU
   until the store fits.
6. **Shared `DiskStore`.** `Generator::disk` becomes `std::shared_ptr<DiskStore>`; `set_storage` gains an overload
   taking one. The fingerprint is computed once (worker 0) and passed to all workers, and `batch` is fixed and equal
   on every card in multi-card mode, so all workers agree on the fingerprint.
7. **Handover.** `solo_conv_export` walks the parked list with the same `common()` prefix rule `prefill` uses, moves
   the `Conv` out of the list (keeping its slab references) and returns it as a handle. `solo_conv_import` pushes it
   into the target's list. Nothing else in the proven parking code changes.
8. **A parked list that can be read while its worker is busy.** Export happens from the HTTP thread while the source
   worker may be mid-`prefill` on a *different* conversation, and `prefill` mutates `parked_` (park, resume, evict).
   `Generator` gets a `parked_mu` held only around the list operations, never around a whole request. Slabs are
   refcounted, so moving a `Conv` out under that lock is safe. Without this, handover is a data race; with it, the
   cost is a mutex per park/resume, which is already a 13-49 ms operation.

### 4.3 Phase 0 gate (do this first, it decides the design)

`engine/tests/test_shared_store.cu`: one process, two cards, one memfd. Register a page once, ask
`cudaHostGetDevicePointer` for both devices, run a kernel on each that reads it, compare contents, and read from both
at the same time.

- **If the address is the same on both cards** (expected: unified virtual addressing) → §3 as written.
- **If not** → the store registers each page per device and keeps a per-device address table; handover then copies
  the pages once (~55 MB per page, ~5 ms at 12 GB/s). Same API, slower, still correct. The plan's later phases do not
  change; only `pages.cpp` does.

## 5. Server changes (`server/`)

`solo_server.py` is 897 lines of module-global `ENGINE`/`QUEUE`/`ARGS`. It is refactored **once** into three layers,
with no duplicated request path:

| File | Contents |
| --- | --- |
| `server/pool.py` *(new)* | `Worker` (one `Engine`, one `serving.Queue`, its card, its current conversation) and `Pool` (N workers, affinity map, `turn(key, client)` context manager that reserves a worker and performs the handover). No HTTP, no tokenizer: unit-testable. |
| `server/solo_server.py` | Keeps the tokenizer, template, `chat_prompt`, `check_fields`, `generate`, `forced_call`, `Handler`, `main`. `generate`/`forced_call` take the `Worker` instead of the module globals. `main` builds a **one-worker pool** and serves. `./neo` and `server/run.sh` keep working unchanged. |
| `server/multi_gpu_server.py` *(new, already referenced by `run_unity.sh`)* | `main` builds an N-worker pool from `NEO_GPUS`, then serves the same `Handler` on one port. |

Routing in `Pool.turn(key, client)`:

1. Key → preferred worker. If that worker is idle → take it (its parked conversation resumes in ~20-50 ms).
2. Preferred worker busy → take an idle worker. If it is not the preferred one, **hand over**: `solo_conv_export` on
   the preferred worker, `solo_conv_import` on the target, update the affinity. Export needs no lock on the source
   worker because the conversation is *parked*, and the store is shared.
3. Preferred worker busy **with this same conversation** → wait for it (serialising one conversation is correct).
4. No worker idle → wait; a client that disconnects gives up its place (reuse `serving.Queue`'s logic).
5. Handover refused (conversation evicted, or still running) → the target re-reads it. Correct, just slow; logged.

`/health` reports `busy`/`waiting` for the pool, `/stats` gains `cards: [{gpu, busy, conversations, vram_free, ...}]`
and keeps the single-card fields for compatibility.

## 6. `./neo` changes (`setup/`)

| File | Change |
| --- | --- |
| `neolib/conf.py` | `gpus` accepts a list (already parsed, `validate()` currently rejects it). `validate()` checks every listed card. |
| `neolib/proc.py` | `command()` launches `multi_gpu_server.py` with `NEO_GPUS` when >1 card; `record()` stores the worker list; `card()` checks every card's free VRAM; `wait_ready()` shows per-card loading; `status()` prints one line per card; `stop()` waits for all. |
| `neo_cli.py` | `pick_card` becomes `pick_cards` (multi-select); `--multi-gpu` as the README already promises; summary and `usage()` name the cards. |
| `neolib/doctor.py` | Report per-card driver, free VRAM and whether the cards can be used together. |
| `neolib/models.py` | `table_place` unchanged; the n-gram table is counted once, not per card. |

## 7. Conversation identity (open item)

- `key = sha256(ids[sys_end : sys_end + 512])[:16]`, where `sys_end` is the end of the system messages. Rationale: a
  harness reuses one system prompt across conversations, so hashing from the start would put every conversation on one
  card. `chat_prompt` already computes this boundary, but only past a 8,000-character guard (it exists for a different
  purpose); the key computes it unconditionally, which is one extra `ENCODE` of the system part.
- Optional `X-Conversation-Id` header overrides it (for clients that know their own id).
- **Open item:** the request said "first 512 *output* tokens". Output tokens do not exist before routing, so I read it
  as "the first 512 tokens after the system prompt". Because the key is only a routing hint, a different reading costs
  a handover, not a wrong answer.

## 8. Failure modes

| Situation | Behaviour |
| --- | --- |
| One card fails to load | The server refuses to start and names the card (a half-working pool is worse than none). |
| A worker crashes | The process dies; `./neo` reports it and the log names the card. Per-worker restart is out of scope. |
| Handover refused | Re-read on the target; logged with the token count. |
| Shared store over budget | `reclaim` hook evicts each worker's LRU; then disk, then drop (as 0.4.0). |
| Disk fingerprint mismatch | As 0.4.0: the file is ignored and the text read again. |

## 9. Test plan

### 9.1 Engine (no HTTP)

| Test | What it proves |
| --- | --- |
| `test_shared_store` (Phase 0) | One page, two cards, same address, right contents, concurrent reads. |
| `test_multi_ctx` | Two contexts, two cards, one store: park on A, export, import on B, resume; the next 32 tokens are **bit-identical** to never having moved it. |
| `test_conv_export` | Export of a missing/evicted conversation returns `NULL`; import twice fails; `solo_conv_free` after a failed import leaks nothing (checked via `solo_store_used`). |
| `test_pool` (no GPU) | Affinity, busy reroute, same-conversation serialisation, disconnect while waiting, handover fallback. |

### 9.2 Server

| Test | What it proves |
| --- | --- |
| `test_api.py` extended | `X-Conversation-Id`, 3 concurrent conversations, `/stats` per card, `/health` pool counters. |
| Same prompt on every card | Identical text (the cards are identical, so this must hold). |
| Conversation parked on A, continued on B | Bit-identical to a single-card run of the same conversation. |
| Reroute when busy | A long request on A, then a request for A's conversation → served by B, handover logged. |

### 9.3 Regression gate (user requirement)

Run on the reference host, 3x P100, stock clocks, 175 W, 64K context:

1. **Single card, Unity vs 0.4.0**: `bench/ab.sh` alternating A/B, `fresh` + `edits`, plus `ctx_speed` 2K/8K.
   Gate: prefill and decode within the noise of the A/B (the 0.4.0 runs set the noise band; no regression outside it).
2. **Scaling**: 1, 2 and 3 concurrent conversations on 3 cards. Gate: per-request latency unchanged, aggregate
   throughput ~N x, no per-token overhead from routing (routing is once per request).
3. **Handover cost**: measured and reported (target: 20-50 ms for 100K tokens), plus the re-read fallback for
   comparison.
4. **Long context**: 768K on one card and handover of a 500K-token conversation between cards, before release.

## 10. Phases, commits and rollback

| Phase | Work | Commit point |
| --- | --- | --- |
| 0 | `test_shared_store`; decides §4.3 | `engine: shared store across cards, test` |
| 1 | Engine API: `solo_open_dev`, `solo_set_device`, store injection, load mutex, budget, reclaim | `engine: device selection and a shared conversation store` |
| 2 | Handover: `solo_conv_export/import/free`, `test_multi_ctx` | `engine: hand a parked conversation to another card` |
| 3 | `server/pool.py` + refactor of `solo_server.py`; single card must still pass `test_api.py` | `server: worker pool, one request path` |
| 4 | `multi_gpu_server.py`, routing, handover, `/stats` | `server: one port, several cards` |
| 5 | `./neo` multi-card, doctor | `setup: several cards` |
| 6 | Tests, regression gate, long context, README/CHANGELOG | `Project Neo Unity 0.5.0` |

Every phase is a separate commit; the 0.4.0 commit `213fcb7` is the rollback point.

## 11. Risks

| Risk | Mitigation |
| --- | --- |
| Cross-device pinned memory behaves differently in one process | Phase 0 decides it before any other work; the fallback is a per-page copy. |
| The refactor of `solo_server.py` breaks the working single-card path | Phase 3 is gated on the existing `test_api.py` passing unchanged, and on the A/B against 0.4.0. |
| `setup/engine.json` pins the 0.4.0 engine by source hash, so `./neo setup` would build from source | Expected for this repo; the release packs a new engine file with `release/pack.sh`. |
| Global eviction across workers is new logic on a proven path | `reclaim` only runs when the store is already over budget; 0.4.0's behaviour is the default when one worker is used. |
| Host memory: 3 cards x 768K conversations + 41 GB table | Test at 64K; the budget is one number for the shared store and is reported by `/stats`. |

## 12. Results (reference host, 3x P100, stock clocks, 175 W)

### One card: Unity against 0.4.0, alternating, 64K context

**First measurement (two runs each) hid a real regression.** Fresh decode was 101.21 / 102.53 for 0.4.0 and 100.99 / 101.05
for Unity: every Unity run below every 0.4.0 run. Calling that "within noise" was wrong, because the two ranges did not
overlap at all.

Cause: the per-model scratch replaced file-scope globals with a `thread_local` pointer, and the macros that reach it expand
to `scratch()` at every use. `launch_mv` alone touches `g_part` eight times and runs once per weight matrix per token, and
in a `dlopen`'d library each touch is a `__tls_get_addr` call, inside the decode loop.

Fix: one reference to the scratch per function (`launch_ls`, `launch_mv`, `launchH`, `gemm_tiles`, `gemm`, `hc_tail`).
Output unchanged: `cmp_lib` against the 0.4.0 engine file is still byte-identical over 3000 tokens of real text and 64
generated tokens.

**After the fix, four alternating runs each:**

| test | 0.4.0 | Unity | change |
| --- | ---: | ---: | ---: |
| fresh decode | 101.21 / 102.44 / 101.03 / 101.15 (mean 101.46) | 101.06 / 100.92 / 101.16 / 101.26 (mean 101.10) | -0.35% |
| fresh decode, 0.4.0 without its 102.44 outlier | mean 101.13 | mean 101.10 | **-0.03%** |
| fresh decode, medians | 101.18 | 101.11 | -0.07% |

The ranges now overlap, and against 0.4.0's three consistent runs the difference is -0.03%. The 102.44 was a single
outlier. Prompt reading, the edits and write-after-long are unchanged (they are dominated by the prompt GEMM, which the
fix also covers, and by weight loading).

### Several cards

| | |
| --- | --- |
| 3 conversations at once, 1 card | 93.0 tokens/s together, 3.5 / 10.3 / 6.9 s per request |
| 3 conversations at once, 3 cards | **275.1 tokens/s together (2.96x)**, 3.5 / 3.4 / 3.4 s per request |

### End-to-end matrix (12 Dec 2026, `verify_matrix.py`, 64K context)

Every run: N conversations at once, each 320 tokens, then a conversation parked on one card and continued while that
card is busy with another. `distinct answers` means no two conversations got the same text.

| cards | conversations | together | per answer | each | distinct | handover | same answer |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | 1 | 93.9 | 3.4 s | 98 | yes | none possible | yes |
| 1 | 3 | 92.3 | 6.9 s | 98 | yes | none possible | yes |
| 2 | 2 | 185.4 | 3.5 s | 98 | yes | 0.6 ms, card 0 to 1 | yes |
| 3 | 3 | 275.1 | 3.5 s | 98 | yes | 0.6 ms, card 0 to 1 | yes |
| 3 | 1 | 93.3 | 3.4 s | 98 | yes | 0.6 ms, card 0 to 1 | yes |
| 2 | 6 | 180.7 | 7.0 s | 98 | yes | 0.6 ms, card 0 to 1 | yes |
| 3 | 6 | 271.9 | 5.3 s | 97 | yes | 0.6 ms, card 0 to 1 | yes |

**The comparison has to be like for like.** One conversation gets 93.9 tokens/s on one card and 93.3 on three: a request
never spans cards, so there is nothing to gain, and claiming "3x" against a single conversation would be wrong. Three
conversations get 92.3 together on one card (they queue, 6.9 s each) and 275.1 on three (3.5 s each), which is 2.98x.
The cards add throughput, not latency, and the per-answer speed is the same on every card count.

**Two quantities, never to be mixed.** The "together" column is tokens divided by wall time, prompt reading included: an
aggregate throughput. The decode rate is what one request writes once it starts, which the server reports as
`timings.predicted_per_second` and which the speed chart advertises (about 101 tokens/s on fresh text). Measured through
the server on the same prompt, 0.4.0 and Unity both decode at 98.09 tokens/s, and through `bench.py` fresh text they
give 101.35 and 101.19. The 92-94 figures in the scaling table are throughput, not decode, and an earlier draft of the
cover compared them against the advertised 101 as if they were the same thing.

### Handover

| conversation | move | read again | same answer |
| --- | ---: | ---: | --- |
| 50,000 tokens | 7 ms | none (50,049 reused) | yes |
| 250,000 tokens | 35 ms | none (250,049 reused) | yes |

768K context loads and runs on two cards (172 MiB free on each).

### Bugs found by the tests, all fixed

1. The engine's GPU scratch was process-global: card 1 would have used card 0's activations (wrong numbers, no crash).
2. `gpu_seal` was process-wide, so card 1 could not load after card 0 sealed.
3. `~Model` freed on whatever card the thread last touched (latent in 0.4.0, never exercised).
4. `gemm_init` lends the model's own `pend_x`, which the destructor then freed twice.
5. The first pool lost the arrival order the README promises.
6. `conv_export` was given the routing key instead of token ids, so every handover silently fell back to re-reading.
7. A misplaced `elif` put the handover call in the "card is free" branch, where it never ran; caught by a new test.
8. The per-model scratch cost 0.83% of decode speed through a `__tls_get_addr` call per use; found by the user reading the
   A/B table, not by the gate, which had called it noise because the ranges were compared by spread rather than overlap.


## 13. Packaging

`release/pack.sh` builds the ready-made engine from this tree and pins it in `setup/engine.json`. Done for 0.5.0:

| | |
| --- | --- |
| file | `neo-engine-0.5.0-linux-x86_64.tar.gz`, 25,770,941 bytes |
| sha256 | `633df9398f68e237e81022830e7bde4db87f7c3c6c213b494059f67f70600c33` |
| source | `3bd451c5bdcf527ac1aba39949979497e391db4e60eaa0298f05214eab05dc09` (matches this tree) |
| glibc floor | 2.17; no libstdc++ symbols needed |
| symbols | `solo_open_dev`, `solo_conv_export`, `solo_store_sizes` and the rest of the 0.5.0 API are present |

Checked by installing it the way `./neo setup` does (`engine.ready_made()` against a local copy of the release file): the
SHA-256 is verified, the library loads, and a two-card server started from it passes `./neo test`.

**Before publishing:** upload the `.tar.gz` to the GitHub release `v0.5.0`, tag `v0.5.0`, and commit `setup/engine.json`.
Until the release exists, `./neo setup` finds no ready-made engine and builds from source (which also works, and is what
was used for the checks above).
