// Project Muse: DFlash2 draft model (own runtime, shares target embeddings/output head).
#pragma once

#include <memory>
#include <string>
#include <vector>

class MuseEngine;

class DFlashDraft {
public:
    DFlashDraft(const std::string & model_path, MuseEngine & target, int max_ctx, int max_chunk);
    ~DFlashDraft();
    DFlashDraft(const DFlashDraft &) = delete;
    DFlashDraft & operator=(const DFlashDraft &) = delete;

    // Target features [tokens][5][6656] from the target's captured layer inputs.
    void inject(const float * features_host, int n_tokens, int start_pos);
    // Produce up to n_max greedy draft tokens following anchor_id at position pos0.
    void draft_greedy(int anchor_id, int pos0, int n_max, std::vector<int> & out);
    int block_size() const;
    size_t kv_state_bytes() const;
    int kv_capacity() const;
    size_t kv_rows_bytes(int rows) const;
    void save_kv_state(uint8_t * host) const;
    void restore_kv_state(const uint8_t * host);
    void save_kv_rows(uint8_t * host, int slot_start, int rows) const;
    void begin_save_kv_rows_async(uint8_t * host, int slot_start, int rows);
    void wait_kv_saves();
    bool init_kv_cache(int slots);
    void save_kv_cache(int slot) const;
    void restore_kv_cache(int slot);
    void restore_kv_rows(const uint8_t * host, int slot_start, int rows);
    void restore_kv_blocks(const uint8_t * const * hosts, const int * starts,
                           const int * rows, int nblocks);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
