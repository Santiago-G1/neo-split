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

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
