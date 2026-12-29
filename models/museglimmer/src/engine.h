// Project Muse: complete dense prefill engine (own runtime, no llama.cpp/ggml).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct MuseEngineOptions {
    int max_ctx = 262144;   // full-layer KV capacity
    int max_chunk = 384;    // tokens per chunk; SWA ring capacity = window + max_chunk
    bool need_all_logits = false; // allocate per-row logits buffer (PPL/logitsall)
    bool decode_mode = false;     // N=1 decode: Q4_K GEMV, no half weight cache
    bool preload_emb_ram = false; // copy token_embd to host RAM (spec decode stability)
    std::vector<int> capture_layers; // residual inputs to capture per token, in this order
    bool capture_output_hidden = false; // normalized final hidden for every prefill token
};

class MuseEngine {
public:
    explicit MuseEngine(const std::string & model_path, const MuseEngineOptions & opt = {});
    ~MuseEngine();
    MuseEngine(const MuseEngine &) = delete;
    MuseEngine & operator=(const MuseEngine &) = delete;

    int n_layers() const;
    int n_vocab() const;

    // Run N tokens at global positions start_pos..start_pos+N-1. KV state is kept in the
    // layer caches. If compute_logits, writes n_vocab floats for the last token to logits_host.
    void prefill(const int * ids, int N, int start_pos, bool compute_logits, float * logits_host);

    // After prefill, compute per-row NLL of the supplied targets for the first n_rows tokens
    // of the last internal chunk (requires n_rows <= the last chunk size).
    void nll_last_chunk(const int * targets, int n_rows, float * nll_host);
    // Compute all-vocab logits for the first n_rows tokens of the last internal chunk.
    void logits_last_chunk(int n_rows, float * logits_host);

    // Draft-model support: last prefill captured residual features and helper projections.
    const float * captured_features() const; // [captured_tokens][capture_layers][H]
    int captured_tokens() const;
    int capture_layers_count() const;
    void embedding_rows_into(const int * ids, int n, float * out_dev);
    void head_logits_from_host(const float * hidden_host, int rows, float * logits_host, bool apply_target_transform = false);
    // Per-row top-k of raw head logits for a host hidden batch (draft proposals).
    void head_topk_from_host(const float * hidden_host, int rows, int k, int * ids_host, float * vals_host);
    // Argmax of the target-transformed head for the first rows of the last internal chunk.
    void verify_argmax_last_chunk(int rows, int * ids_host);
    // When capture_output_hidden is set: normalized final hidden [rows][H] of the last prefill.
    const float * captured_hidden() const;
    int captured_hidden_rows() const;
    // Eagerly load the output head split shards (decode warm-up, outside timed generation).
    void preload_head_split();
    // Optional half-weight cache for prompt chunks in decode mode. Call after the
    // drafter and output head are loaded so the VRAM budget sees their footprint.
    void setup_decode_weight_cache();
    // Enable/disable target feature capture for subsequent prefill calls. Used by the
    // server to prefill long prompt prefixes without allocating the full capture buffer.
    void set_capture_enabled(bool enabled);

    // Prefix cache support: save/restore the sliding-window KV rings while leaving the
    // full-attention KV slots in place. A request that extends the previous prompt can
    // prefill only its suffix.
    size_t swa_state_bytes() const;
    int swa_capacity() const;
    size_t swa_rows_bytes(int rows) const;
    void save_swa_state(void * host) const;
    void restore_swa_state(const void * host);
    void save_swa_rows(void * host, int slot_start, int rows) const;
    void begin_save_swa_rows_async(void * host, int slot_start, int rows);
    void wait_state_saves();
    bool init_swa_cache(int slots);
    void save_swa_cache(int slot) const;
    void restore_swa_cache(int slot);
    void restore_swa_rows(const void * host, int slot_start, int rows);
    void restore_swa_blocks(const void * const * hosts, const int * starts,
                            const int * rows, int nblocks);
    // Full-attention KV rows: checkpoint parking copies only the rows that leave
    // the shared GPU prefix, so aborted branches stay recoverable.
    size_t full_kv_row_bytes() const;
    size_t full_kv_state_bytes(int rows) const;
    void save_full_kv_rows(void * host, int host_rows, int gpu_start, int dst_row, int row_count) const;
    void restore_full_kv_rows(const void * host, int host_rows, int gpu_start, int src_row, int row_count);
    void copy_full_kv_host_rows(const void * src, int src_rows, void * dst, int dst_rows,
                                int dst_row, int row_count) const;
    // Floats per captured token: capture_layers_count() * hidden size.
    int capture_feature_stride() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
