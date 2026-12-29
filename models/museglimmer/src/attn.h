// Project Muse: q8_0 KV cache and prefill attention (own CUDA implementation).
#pragma once

#include <cstdint>

namespace muse {

struct KVCacheView {
    uint8_t * k = nullptr;       // [capacity][n_kv_heads][head_dim/32] blocks of q8_0 (34 B)
    uint8_t * v = nullptr;
    int capacity = 0;
    int n_kv_heads = 2;
    int head_dim = 128;
    bool is_swa = false;
};

// Quantize and store N new K and V rows starting at global position start_pos.
// K/V have layout [N][n_kv_heads][head_dim] in fp32. For SWA layers the cache is a
// ring of `capacity` positions; for full layers capacity must cover start_pos + N.
void kv_cache_store(const KVCacheView & cache, const float * k, const float * v, int N, int start_pos);
// Same store after mandatory FWHT rotation: H128 on K and H64 on V.
void kv_cache_store_rot(const KVCacheView & cache, const float * k, const float * v, int N, int start_pos);

// Prefill attention for one new chunk. q and out have layout [N][n_q_heads][head_dim].
// GQA: q head h uses kv head h / (n_q_heads / n_kv_heads). Causal; SWA window from cache.is_swa
// and the supplied window (full layers use the whole history).
void attention_prefill(const float * q, const KVCacheView & cache, float * out, int N,
                       int n_q_heads, int start_pos, int window, float scale);
// Non-causal attention for DFlash noise blocks: each query attends to every cached
// position in [query_pos-window+1, start_pos+N-1].
void attention_prefill_noncausal(const float * q, const KVCacheView & cache, float * out, int N,
                                 int n_q_heads, int start_pos, int window, float scale);

} // namespace muse
