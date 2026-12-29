// Project Muse: Muse-specific elementwise/reduction/normalization ops (own CUDA implementation).
#pragma once

#include <cstdint>

namespace muse {

// token_embd rows: Q4_K rows [n_vocab][ne0] in device memory; ids are device int32 tokens.
void embedding_q4k_rows(const uint8_t * emb, int64_t ne0, int n_tokens, const int * ids, float * out);
// x [rows][cols] -> y; w may be null. fp32.
void rms_norm_f32(const float * x, const float * w, int rows, int cols, float eps, float * y);
// x [rows][heads][head_dim] with per-head RMSNorm and shared weight [head_dim].
void rms_norm_heads_f32(const float * x, const float * w, int rows, int heads, int head_dim, float eps, float * y);
// in-place normal RoPE (pairs of consecutive channels) on the first n_rot channels of each head.
void rope_norm_f32(float * x, int rows, int heads, int head_dim, int n_rot, int start_pos, float freq_base);
// in-place NeoX RoPE (pairs j and j+n_rot/2) on the first n_rot channels of each head.
void rope_neox_f32(float * x, int rows, int heads, int head_dim, int n_rot, int start_pos, float freq_base);
// in-place normalized Sylvester-Walsh-Hadamard transform on n_rot-sized blocks of each head.
void fwht_rotate_f32(float * x, int rows, int heads, int head_dim, int n_rot);
// out = silu(gate) * up.
void swiglu_f32(const float * gate, const float * up, int64_t n, float * out);
// gate/up packed as [rows][2*cols] (gate then up per row); out = silu(gate) * up.
void swiglu_split_f32(const float * gu, int rows, int cols, float * out);
// out = x * sigmoid(gate).
void sigmoid_gate_f32(const float * x, const float * gate, int64_t n, float * out);
// in-place x = cap * tanh(x * scale / cap). cap <= 0 means only multiply by scale.
void logits_scale_softcap_f32(float * x, int64_t n, float scale, float cap);
// out = a + b.
void add_f32(const float * a, const float * b, int64_t n, float * out);
// Split [rows][2*q_dim + 2*kv_dim] (q,k,v,gate rows) into the four per-token buffers.
void split_qkvg_f32(const float * src, int rows, int q_dim, int kv_dim,
                    float * q, float * k, float * v, float * gate);
// Split [rows][q_dim + 2*kv_dim] into q, k, v.
void split_qkv_f32(const float * src, int rows, int q_dim, int kv_dim,
                   float * q, float * k, float * v);
// Per-row NLL for targets: logits [rows][n_vocab], targets [rows] (device int32).
void nll_targets_f32(const float * logits, const int * targets, int rows, int n_vocab, float * nll);
// Per-row argmax (ties: lower token id): logits [rows][n_vocab] -> ids [rows].
void argmax_rows_f32(const float * logits, int rows, int n_vocab, int * out_ids);
// Same argmax, also returning the winning value per row.
void argmax_rows_pair_f32(const float * logits, int rows, int n_vocab, int * out_ids, float * out_vals);
// Per-row top-k sorted by value desc, ties lower id; logits are masked in place.
void topk_rows_f32(float * logits, int rows, int n_vocab, int k, int * out_ids, float * out_vals);

} // namespace muse
