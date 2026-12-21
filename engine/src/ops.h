// Project Neo: the model's non-matmul kernels. All take T tokens laid out token-major.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "matvec.h"
#include "qtypes.h"
#include "kvs.h"

namespace solo {

// hyper-connections
void hc_init(const float* x0, float* res, int T, int n_embd, int hc, cudaStream_t st);
void hc_norm(const float* res, const float* w, float* xn, int T, int n_embd, int hc, float eps, cudaStream_t st);
void hc_lo(const float* li, int ld, int n_lo, int hc, bool has_inject, float* lo, float* inject, int T,
           cudaStream_t st);
void hc_mix(const float* xn, const float* gate, float* mixed, int T, int n_embd, int hc, cudaStream_t st);
bool shared_router_fusable(const DW& g, const DW& u, const DW& d, const DW& router);
void shared_gu_router(const DW& g, const DW& u, const float* wsg, const DW& router, const float* x, float* h, float* sg,
                      float* rlog, int T, cudaStream_t st);
void shared_down_q8l(const DW& d, const float* h, const float* sg, float* moe, int T, cudaStream_t st);
void hc_post(float* res, const float* out, const float* inject, int T, int n_embd, int hc, cudaStream_t st);
// hc_post, then hc_norm of the updated residual into xn (one launch, same values)
void hc_post_norm(float* res, const float* out, const float* inject, const float* w, float* xn, int T, int n_embd,
                  int hc, float eps, cudaStream_t st);
// hc_post, then hc_norm of the updated residual into xn (one launch, same values)
void hc_post_norm(float* res, const float* out, const float* inject, const float* w, float* xn, int T, int n_embd,
                  int hc, float eps, cudaStream_t st);

// gated delta net
void gdn_conv(const float* qkvz, int ld, float* conv_state, const float* w, float* out, int T, int channels, bool commit,
              cudaStream_t st);
void gdn_gates(const float* ba, const float* dt, const float* a, float* beta, float* g, int T, int nvh,
               cudaStream_t st);
void gdn_delta(const float* qkv, float* state, const float* beta, const float* g, float* out, int T, int nkh, int nvh, bool commit,
               float eps, cudaStream_t st, float* kq = nullptr);  // kq: 2 T nkh 128 floats of scratch, for T >= 17
void gdn_out_norm(const float* o, const float* z, int ldz, const float* w, float* out, int T, int nvh, float eps,
                  cudaStream_t st);

// QSA attention. K/V cache per layer: [ctx][n_kv][256] as f16, or q8_0 blocks (Hadamard-rotated) when int8.
// KVView: kvs.h
void qsa_prep(const float* qf, const float* kin, const float* vin, const float* q_norm, const float* k_norm,
              float* q_out, KVView kv, const int* dpos, int T, int n_head, int n_kv, float eps, float rope_base,
              int n_rot, cudaStream_t st);
// cells/ncell (optional): per token a list of cache positions to attend (QSA selection), ncell[t] < 0 = dense.
// dpos: device position of the first token; pos0 (host) sizes the grid unless nch_force > 0.
void qsa_attend(const float* q, KVView kv, float* out, float* part, int pos0, const int* dpos, int T, int n_head,
                int n_kv, float scale, cudaStream_t st, const int* cells = nullptr, const int* ncell = nullptr,
                int lmax = 0, int nch_force = 0, int t1 = 0, int t2 = 0, const float* gate_qf = nullptr);
// t1, t2 (t2 > 0; cells lists, T > 16): only the tokens [t1, t2) of the chunk

// QSA indexer (llama.cpp build_qsa_sel): blocks of kpool=4 cells, each scored by one pooled key = rope(rms(mean of
// the members' raw keys)) at the block's first position; a token at p sees floor((p+1)/4) blocks plus its
// (p+1)%4-cell tail; when it sees more than top_blocks blocks it attends to the top_blocks best plus the tail.
// kraw [T][128]: raw keys of this chunk; ring [4][128]: raw keys of the not yet pooled cells; pk [blocks][128].
// kst: floats between groups of 1,024 blocks in pk
void idx_pool(const float* kraw, float* ring, float* pk, size_t kst, const float* k_norm, const int* dpos, int T, float eps,
              float rope_base, int n_rot, cudaStream_t st);
// q [T][heads][128] normalized+roped in place; cells [T][lmax], ncell [T]. scores: scratch of score_cap floats; the tokens are
// scored in as many groups as fit. pos0 < 0: not known to the host (graph capture), the whole context is covered
void idx_select(float* q, const float* q_norm, const float* pk, size_t kst, float* scores, size_t score_cap, int nvmax, int* cells, int* ncell,
                const int* dpos, int pos0, int T, int heads, int top_blocks, int lmax, float eps, float rope_base, int n_rot,
                cudaStream_t st);
// decode T=1: runs qsa_prep in extra blocks of the score kernel (independent after the QKV matmuls)
void idx_select_qsa_prep(float* q, const float* q_norm, const float* pk, size_t kst, float* scores, size_t score_cap, int nvmax, int* cells, int* ncell,
                const int* dpos, int pos0, int T, int heads, int top_blocks, int lmax, float eps, float rope_base, int n_rot,
                const float* qf, const float* kin, const float* vin, const float* qsa_qnorm, const float* qsa_knorm,
                float* q_out, KVView kv, int n_head, int n_kv, cudaStream_t st);
void gate_sigmoid_mul(float* o, const float* qf, int T, int n_head, int head_dim, cudaStream_t st);

// MoE
void router_topk(const float* logits, int* ids, float* w, int T, int n_expert, int n_used, cudaStream_t st);
void router_topk_shared_down(const float* logits, int* ids, float* w, const DW& d, const float* h, const float* sg,
                            float* moe, int T, int n_expert, int n_used, cudaStream_t st);
void moe_gate_up(const DW& g, const DW& u, const float* x, const int* ids, float* h, int T, int n_used,
                 cudaStream_t st);
void moe_down(const DW& d, const float* h, const int* ids, const float* w, float* y, int T, int n_used,
              cudaStream_t st, bool accum = false);
void silu_mul(const float* g, const float* u, float* h, int n, cudaStream_t st);
void ffn_combine(float* moe, const float* sh, const float* sg, int T, int n_embd, cudaStream_t st);

// PLE: gate, the gated value, the normalized conv input; then the dilated conv and the residual update
void ple_apply(float* res, const float* key, const float* value, const float* nk, const float* nq,
               const float* nc, const float* conv_w, float* hist, float* scratch, int T, int n_embd, int hc,
               int kern, int dil, float eps, cudaStream_t st, bool commit = true);
void ple_commit(const float* B, const float* conv_w, float* hist, int n, int C, cudaStream_t st);

// misc
void q8_round(float* x, int K, int T, cudaStream_t st);
void vec_mul(float* x, int n, float s, cudaStream_t st);
void bf16_rows_to_f32(const uint16_t* src, float* dst, int n, cudaStream_t st);

}  // namespace solo

namespace solo {
void mtp_prep(const float* x0, const float* hin, const float* enorm, const float* hnorm, float* eh, int T, int n_embd,
              int hc, float eps, cudaStream_t st);
}

#include "gemm.h"
namespace solo {
// expert kernels for windows grouped by expert (tiles from moe_build_tiles with tile width 16): each expert's rows
// are read and decoded once per window. eg/eu/yp are indexed by pair (token*n_used + slot).
void moe_gate_up_g(const DW& g, const DW& u, const float* x, const int* pairs, const int* toks, const GTile* tiles,
                   const int* ntiles, int max_tiles, float* eg, float* eu, cudaStream_t st);
void moe_down_g(const DW& d, const float* h, const int* pairs, const GTile* tiles, const int* ntiles, int max_tiles,
                float* yp, cudaStream_t st);
}
namespace solo {
// shared expert for small windows: moe[t] += (Wd silu(Wg x) (Wu x)) * sigmoid(w_sg . x), two launches
void shared_ffn(const DW& g, const DW& u, const DW& d, const float* wsg, const float* x, float* h, float* sg,
                float* moe, int T, cudaStream_t st);
}
namespace solo {
// hc mixer tail (hc_lo + up-projection + hc_mix) in one launch, for small windows
uint32_t i3l_repack(uint8_t* d, int64_t K, int64_t nrows, cudaStream_t st);
uint32_t d2l_repack(uint32_t type, uint8_t* d, int64_t K, int64_t nrows, cudaStream_t st);
// round 7: hc_post_norm (mode 2) / hc_norm (mode 1) / nothing (mode 0) + down_inject matvec + hc_up_mix in one
// persistent launch (hctail.cuh); Q8L di (K = 4 n_embd, M = 256 or 260) and up (K = 256), T <= 8. False if not usable.
bool hc_tail(const DW& di, const DW& up, float* res, const float* out, const float* inject_in, const float* nw,
             float* xn, float* mixed, float* inject_out, int mode, int T, int n_embd, float eps, cudaStream_t st,
             const uint8_t* up_q6h = nullptr);
void hc_tail_init();      // its scratch (allocated once)
size_t hc_tail_vram();    // bytes hc_tail_init takes
void hc_up_mix(const DW& up, const float* part, int P, int nr, bool has_inject, const float* xn, float* mixed, float* inject,
               int T, int n_embd, cudaStream_t st);
}
namespace solo {
// GDN core for small windows in one launch: beta/alpha from W_ba (BF16), gates, delta rule, gated RMS norm;
// writes beta and g (for the deferred-commit replay) and the normalized outputs
void gdn_fused(const float* qkv, const float* x, const uint16_t* wba, const float* dt, const float* a, float* state,
               const float* z, int ldz, const float* nw, float* out, int T, int nkh, int nvh, int K, float eps,
               bool commit, float* beta_out, float* g_out, cudaStream_t st, uint32_t wba_type = T_BF16, int wba_rb = 0);
}
