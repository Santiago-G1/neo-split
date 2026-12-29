// Project Muse: q8_0 KV cache and prefill attention.
#include "attn.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace muse {

namespace {

struct alignas(2) block_q8_0 {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "q8_0 block must be 34 bytes");

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Scratch for split-KV full attention: at most ~4480 (token, head, split) nodes.
constexpr int kSplitNodes = 8192;
__device__ float g_split_o[kSplitNodes * 128];
__device__ float g_split_ml[kSplitNodes * 2];

// One block of 128 threads (4 warps) per (token, kv head, K/V kind).
__global__ void __launch_bounds__(128) k_kv_store(
        const float * __restrict__ k, const float * __restrict__ v,
        uint8_t * __restrict__ kc, uint8_t * __restrict__ vc,
        int N, int nkv, int head_dim, int start_pos, int capacity, int is_swa, int do_fwht) {
    const int idx = blockIdx.x;
    const int kind = idx & 1;            // 0 = K, 1 = V
    const int idx2 = idx >> 1;
    const int head = idx2 % nkv;
    const int token = idx2 / nkv;
    if (token >= N) return;

    const int nblk = head_dim / 32;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tid = threadIdx.x;
    if (warp >= nblk) return;

    const int pos = start_pos + token;
    const int slot = is_swa ? (pos % capacity) : pos;
    const float * src = (kind ? v : k) + ((size_t) token * nkv + head) * head_dim;
    __shared__ float sh[128];
    float x;
    if (do_fwht) {
        sh[tid] = src[tid];
        __syncthreads();
        if (kind == 0) {
#pragma unroll
            for (int len = 1; len < 128; len <<= 1) {
                if (tid < 64) {
                    const int grp = tid / len;
                    const int j = tid % len;
                    const int i0 = grp * 2 * len + j;
                    const float u = sh[i0], vv = sh[i0 + len];
                    sh[i0] = u + vv;
                    sh[i0 + len] = u - vv;
                }
                __syncthreads();
            }
        } else {
            if (warp < 2) {
                float * s = sh + warp * 64;
#pragma unroll
                for (int len = 1; len < 64; len <<= 1) {
                    const int grp = lane / len;
                    const int j = lane % len;
                    const int i0 = grp * 2 * len + j;
                    const float u = s[i0], vv = s[i0 + len];
                    s[i0] = u + vv;
                    s[i0 + len] = u - vv;
                    __syncwarp();
                }
            }
        }
        __syncthreads();
        const float inv = kind ? rsqrtf(64.f) : rsqrtf(128.f);
        x = sh[tid] * inv;
    } else {
        x = src[tid];
    }

    float amax = fabsf(x);
    amax = warp_max(amax);
    const float scale = amax > 0.f ? amax / 127.f : 0.f;
    const float inv = scale > 0.f ? 1.f / scale : 0.f;
    const __half hs = __float2half_rn(scale);
    int8_t q = 0;
    if (inv > 0.f) {
        float y = x * inv;
        y = fminf(127.f, fmaxf(-127.f, roundf(y)));
        q = (int8_t) y;
    }
    uint8_t * dst = (kind ? vc : kc) + (((size_t) slot * nkv + head) * nblk + warp) * sizeof(block_q8_0);
    block_q8_0 * b = (block_q8_0 *) dst;
    if (lane == 0) b->d = hs;
    b->qs[lane] = q;
}

__device__ __forceinline__ float cache_get(const uint8_t * cache, int slot, int nkv, int kvhead, int d) {
    const int blk = d >> 5;
    const int within = d & 31;
    const block_q8_0 * b = (const block_q8_0 *) (cache + (((size_t) slot * nkv + kvhead) * 4 + blk) * sizeof(block_q8_0));
    return __half2float(b->d) * (float) b->qs[within];
}

__device__ __forceinline__ float cache_get_ptr(const uint8_t * p, int within) {
    const block_q8_0 * b = (const block_q8_0 *) p;
    return __half2float(b->d) * (float) b->qs[within];
}

// Grid: (n_q_heads/G, ceil(N/BTQ)). BTQ warps per block, one query token per warp; each warp
// processes G query heads that share one KV head, so the block shares K/V across G*BTQ queries.
template <int G, int BTQ, int KTB, bool NONCAUSAL>
__global__ void __launch_bounds__(32 * BTQ) k_attention_prefill(
        const float * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
        float * __restrict__ out, int N, int n_q_heads, int n_q_heads_per_kv, int n_kv_heads,
        int start_pos, int capacity, int window, int is_swa, float scale) {
    const int qhead0 = blockIdx.x * G;
    const int tbase = blockIdx.y * BTQ;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tid = threadIdx.x;
    const int t = tbase + warp;
    const bool valid = t < N;
    const int kvhead = qhead0 / n_q_heads_per_kv;

    int lower = 0, upper = -1;
    if (valid) {
        upper = NONCAUSAL ? (start_pos + N - 1) : (start_pos + t);
        lower = is_swa ? (upper - window + 1 > 0 ? upper - window + 1 : 0) : 0;
        if (NONCAUSAL && is_swa) {
            const int p1 = start_pos + t;
            lower = p1 - window + 1 > 0 ? p1 - window + 1 : 0;
        }
    }

    int key_start = 0;
    if (is_swa) {
        key_start = start_pos + tbase - window + 1;
        if (key_start < 0) key_start = 0;
    }
    int key_end = NONCAUSAL ? (start_pos + N - 1) : (start_pos + tbase + BTQ - 1);
    if (key_end > start_pos + N - 1) key_end = start_pos + N - 1;

    __shared__ float sk[KTB][128], sv[KTB][128];

    float qv[G][4];
    float m[G], lsum[G], o[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -INFINITY;
        lsum[g] = 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) o[g][e] = 0.f;
    }
    if (valid) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float * qp = q + ((size_t) t * n_q_heads + qhead0 + g) * 128;
#pragma unroll
            for (int e = 0; e < 4; ++e) qv[g][e] = qp[lane + 32 * e];
        }
    }

    const size_t slot_stride = (size_t) n_kv_heads * 4 * sizeof(block_q8_0);
    const size_t wrap_bytes = (size_t) capacity * slot_stride;
    int key_slot = is_swa ? (key_start % capacity) : key_start;
    const float scale2 = scale * 1.4426950408889634f;
    const int load_blk = (tid >> 5) & 3;
    const uint8_t * cp = tid < 256
        ? (tid < 128 ? kc : vc) +
              (((size_t) kvhead * 4 + load_blk) * sizeof(block_q8_0)) +
              (size_t) key_slot * slot_stride
        : nullptr;
    for (int kbase = key_start; kbase <= key_end; kbase += KTB) {
        const int cnt = min(KTB, key_end - kbase + 1);
#pragma unroll
        for (int u = 0; u < KTB; ++u) {
            if (u < cnt) {
                if (tid < 256) {
                    if (tid < 128) {
                        sk[u][tid] = cache_get_ptr(cp, lane);
                    } else {
                        sv[u][tid - 128] = cache_get_ptr(cp, lane);
                    }
                    cp += slot_stride;
                    if (is_swa) {
                        if (++key_slot >= capacity) {
                            key_slot = 0;
                            cp -= wrap_bytes;
                        }
                    } else {
                        ++key_slot;
                    }
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int u = 0; u < KTB; ++u) {
            if (u >= cnt) break;
            const int kp = kbase + u;
            if (valid && kp >= lower && kp <= upper) {
                float skv[4], svv[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    skv[e] = sk[u][lane + 32 * e];
                    svv[e] = sv[u][lane + 32 * e];
                }
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    float dot = 0.f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) dot += qv[g][e] * skv[e];
                    dot = warp_sum(dot);
                    const float sc = dot * scale2;
                    const float nm = fmaxf(m[g], sc);
                    const float alpha = exp2_approx(m[g] - nm);
                    const float p = exp2_approx(sc - nm);
                    lsum[g] = lsum[g] * alpha + p;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        o[g][e] = o[g][e] * alpha + p * svv[e];
                    }
                    m[g] = nm;
                }
            }
        }
        __syncthreads();
    }

    if (valid) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float inv = lsum[g] > 0.f ? 1.f / lsum[g] : 0.f;
            float * op = out + ((size_t) t * n_q_heads + qhead0 + g) * 128;
#pragma unroll
            for (int e = 0; e < 4; ++e) op[lane + 32 * e] = o[g][e] * inv;
        }
    }
}

// G=8 specialized layout: lanes = 8 heads x 4 sub-lanes; each sub-lane owns 32 dims.
// Dot products reduce across 4 lanes (2 shuffles) and softmax runs once per 4 lanes.
template <int BTQ, int KTB>
__global__ void __launch_bounds__(32 * BTQ) k_attention_prefill_g8(
        const float * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
        float * __restrict__ out, int N, int n_q_heads, int n_q_heads_per_kv, int n_kv_heads,
        int start_pos, int capacity, int window, int is_swa, float scale) {
    const int qhead0 = blockIdx.x * 8;
    const int tbase = blockIdx.y * BTQ;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tid = threadIdx.x;
    const int t = tbase + warp;
    const bool valid = t < N;
    const int kvhead = qhead0 / n_q_heads_per_kv;
    const int h = lane >> 2;
    const int s = lane & 3;

    int lower = 0, upper = -1;
    if (valid) {
        upper = start_pos + t;
        lower = is_swa ? (upper - window + 1 > 0 ? upper - window + 1 : 0) : 0;
    }
    int key_start = 0;
    if (is_swa) {
        key_start = start_pos + tbase - window + 1;
        if (key_start < 0) key_start = 0;
    }
    int key_end = start_pos + tbase + BTQ - 1;
    if (key_end > start_pos + N - 1) key_end = start_pos + N - 1;

    __shared__ float sk[KTB][160], sv[KTB][160];

    float qv[32];
    if (valid) {
        const float * qp = q + ((size_t) t * n_q_heads + qhead0 + h) * 128 + s * 32;
#pragma unroll
        for (int i = 0; i < 32; i += 4) {
            const float4 v = *(const float4 *) (qp + i);
            qv[i + 0] = v.x; qv[i + 1] = v.y; qv[i + 2] = v.z; qv[i + 3] = v.w;
        }
    }

    float m = -INFINITY, lsum = 0.f;
    float o[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;

    const size_t slot_stride = (size_t) n_kv_heads * 4 * sizeof(block_q8_0);
    const size_t wrap_bytes = (size_t) capacity * slot_stride;
    int key_slot = is_swa ? (key_start % capacity) : key_start;
    const int load_blk = (tid >> 5) & 3;
    const uint8_t * cp = (tid < 128 ? kc : vc) +
                         (((size_t) kvhead * 4 + load_blk) * sizeof(block_q8_0)) +
                         (size_t) key_slot * slot_stride;
    const float scale2 = scale * 1.4426950408889634f;

    for (int kbase = key_start; kbase <= key_end; kbase += KTB) {
        const int cnt = min(KTB, key_end - kbase + 1);
#pragma unroll
        for (int u = 0; u < KTB; ++u) {
            if (u < cnt && tid < 256) {
                if (tid < 128) {
                    sk[u][load_blk * 40 + lane] = cache_get_ptr(cp, lane);
                } else {
                    sv[u][load_blk * 40 + lane] = cache_get_ptr(cp, lane);
                }
                cp += slot_stride;
                if (is_swa) {
                    if (++key_slot >= capacity) {
                        key_slot = 0;
                        cp -= wrap_bytes;
                    }
                } else {
                    ++key_slot;
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int u = 0; u < KTB; ++u) {
            if (u >= cnt) break;
            const int kp = kbase + u;
            if (valid && kp >= lower && kp <= upper) {
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
                for (int i = 0; i < 32; i += 4) {
                    const float4 kv = *(const float4 *) &sk[u][s * 40 + i];
                    d0 = fmaf(qv[i + 0], kv.x, d0);
                    d1 = fmaf(qv[i + 1], kv.y, d1);
                    d2 = fmaf(qv[i + 2], kv.z, d2);
                    d3 = fmaf(qv[i + 3], kv.w, d3);
                }
                float dot = (d0 + d1) + (d2 + d3);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                const float sc = dot * scale2;
                const float nm = fmaxf(m, sc);
                const float alpha = exp2_approx(m - nm);
                const float p = exp2_approx(sc - nm);
                lsum = lsum * alpha + p;
#pragma unroll
                for (int i = 0; i < 32; i += 4) {
                    const float4 vv = *(const float4 *) &sv[u][s * 40 + i];
                    o[i + 0] = o[i + 0] * alpha + p * vv.x;
                    o[i + 1] = o[i + 1] * alpha + p * vv.y;
                    o[i + 2] = o[i + 2] * alpha + p * vv.z;
                    o[i + 3] = o[i + 3] * alpha + p * vv.w;
                }
                m = nm;
            }
        }
        __syncthreads();
    }

    if (valid) {
        const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
        float * op = out + ((size_t) t * n_q_heads + qhead0 + h) * 128 + s * 32;
#pragma unroll
        for (int i = 0; i < 32; i += 4) {
            const float4 v = make_float4(o[i + 0] * inv, o[i + 1] * inv,
                                         o[i + 2] * inv, o[i + 3] * inv);
            *(float4 *) (op + i) = v;
        }
    }
}

// G=16 specialized layout: 16 heads x 2 sub-lanes; each sub-lane owns 64 dims.
template <int BTQ, int KTB, bool IS_SWA>
__global__ void __launch_bounds__(32 * BTQ, (KTB <= 8 ? 2 : 1)) k_attention_prefill_g16(
        const float * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
        float * __restrict__ out, int N, int n_q_heads, int n_q_heads_per_kv, int n_kv_heads,
        int start_pos, int capacity, int window, int is_swa, float scale, int tile_tokens) {
    const int qhead0 = blockIdx.x * 16;
    const int tbase = blockIdx.y * tile_tokens;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tid = threadIdx.x;
    const int t = tbase + warp;
    const bool valid = warp < tile_tokens && t < N;
    const int kvhead = qhead0 / n_q_heads_per_kv;
    const int h = lane >> 1;
    const int s = lane & 1;

    int lower = 0, upper = -1;
    if (valid) {
        upper = start_pos + t;
        lower = IS_SWA ? (upper - window + 1 > 0 ? upper - window + 1 : 0) : 0;
    }
    int key_start = 0;
    if constexpr (IS_SWA) {
        key_start = start_pos + tbase - window + 1;
        if (key_start < 0) key_start = 0;
    }
    int key_end = start_pos + tbase + tile_tokens - 1;
    if (key_end > start_pos + N - 1) key_end = start_pos + N - 1;

    __shared__ __align__(16) __half sk[2][KTB][144];
    __shared__ __align__(16) __half sv[2][KTB][144];

    __half2 qh[32];
    if (valid) {
        const float * qp = q + ((size_t) t * n_q_heads + qhead0 + h) * 128 + s * 64;
#pragma unroll
        for (int i = 0; i < 64; i += 4) {
            const float4 v = *(const float4 *) (qp + i);
            qh[i / 2 + 0] = __floats2half2_rn(v.x, v.y);
            qh[i / 2 + 1] = __floats2half2_rn(v.z, v.w);
        }
    }

    float m = -INFINITY, lsum = 0.f;
    __half2 o2[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o2[i] = __float2half2_rn(0.f);

    const size_t slot_stride = (size_t) n_kv_heads * 4 * sizeof(block_q8_0);
    const size_t wrap_bytes = (size_t) capacity * slot_stride;
    int key_slot = IS_SWA ? (key_start % capacity) : key_start;
    const int load_blk = (tid >> 5) & 3;
    const int load_dim = (tid < 128) ? tid : tid - 128;
    const uint8_t * cp = (tid < 128 ? kc : vc) +
                         (((size_t) kvhead * 4 + load_blk) * sizeof(block_q8_0)) +
                         (size_t) key_slot * slot_stride;
    const float scale2 = scale * 1.4426950408889634f;

    const int sub = load_dim >> 6;
    const int off = sub * 72 + (load_dim & 63);
    float tmp[KTB];
    int cnt = min(KTB, key_end - key_start + 1);
#pragma unroll
    for (int u = 0; u < KTB; ++u) {
        if (u < cnt) {
            tmp[u] = cache_get_ptr(cp, lane);
            cp += slot_stride;
            if constexpr (IS_SWA) {
                if (++key_slot >= capacity) {
                    key_slot = 0;
                    cp -= wrap_bytes;
                }
            }
        }
    }
#pragma unroll
    for (int u = 0; u < KTB; ++u) {
        if (u < cnt) {
            if (tid < 128) sk[0][u][off] = __float2half_rn(tmp[u]);
            else sv[0][u][off] = __float2half_rn(tmp[u]);
        }
    }
    __syncthreads();
    int slot = 0;
    int kbase = key_start;
    for (;;) {
        const int next_base = kbase + KTB;
        const bool has_next = next_base <= key_end;
        const int next_cnt = has_next ? min(KTB, key_end - next_base + 1) : 0;
        if (has_next) {
#pragma unroll
            for (int u = 0; u < KTB; ++u) {
                if (u < next_cnt) {
                    tmp[u] = cache_get_ptr(cp, lane);
                    cp += slot_stride;
                    if constexpr (IS_SWA) {
                        if (++key_slot >= capacity) {
                            key_slot = 0;
                            cp -= wrap_bytes;
                        }
                    }
                }
            }
        }

        auto process_key = [&](int u) {
                __half2 d2[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) d2[k] = __float2half2_rn(0.f);
#pragma unroll
                for (int i = 0; i < 64; i += 8) {
                    const uint4 kk = *(const uint4 *) &sk[slot][u][s * 72 + i];
                    const __half2 *kp = (const __half2 *) &kk;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        d2[k] = __hfma2(qh[i / 2 + k], kp[k], d2[k]);
                    }
                }
                const __half2 s01 = __hadd2(d2[0], d2[1]);
                const __half2 s23 = __hadd2(d2[2], d2[3]);
                const __half2 ds = __hadd2(s01, s23);
                float dot = __low2float(ds) + __high2float(ds);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                const float sc = dot * scale2;
                if (!__any_sync(0xffffffffu, sc > m)) {
                    const float p = exp2_approx(sc - m);
                    lsum += p;
                    const __half2 p2 = __float2half2_rn(p);
#pragma unroll
                    for (int i = 0; i < 64; i += 8) {
                        const uint4 vv = *(const uint4 *) &sv[slot][u][s * 72 + i];
                        const __half2 *vp = (const __half2 *) &vv;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int q = i / 2 + k;
                            o2[q] = __hfma2(p2, vp[k], o2[q]);
                        }
                    }
                } else {
                    const float nm = fmaxf(m, sc);
                    const float alpha = exp2_approx(m - nm);
                    const float p = exp2_approx(sc - nm);
                    lsum = lsum * alpha + p;
                    const __half2 a2 = __float2half2_rn(alpha);
                    const __half2 p2 = __float2half2_rn(p);
#pragma unroll
                    for (int i = 0; i < 64; i += 8) {
                        const uint4 vv = *(const uint4 *) &sv[slot][u][s * 72 + i];
                        const __half2 *vp = (const __half2 *) &vv;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int q = i / 2 + k;
                            o2[q] = __hfma2(p2, vp[k], __hmul2(a2, o2[q]));
                        }
                    }
                    m = nm;
                }
        };
        const bool full_group = valid && (kbase >= lower) && (kbase + cnt - 1 <= upper);
        if (full_group) {
#pragma unroll
            for (int u = 0; u < KTB; ++u) {
                if (u >= cnt) break;
                process_key(u);
            }
        } else {
#pragma unroll
            for (int u = 0; u < KTB; ++u) {
                if (u >= cnt) break;
                const int kp = kbase + u;
                if (valid && kp >= lower && kp <= upper) process_key(u);
            }
        }

        if (!has_next) break;
#pragma unroll
        for (int u = 0; u < KTB; ++u) {
            if (u < next_cnt) {
                if (tid < 128) sk[slot ^ 1][u][off] = __float2half_rn(tmp[u]);
                else sv[slot ^ 1][u][off] = __float2half_rn(tmp[u]);
            }
        }
        __syncthreads();
        slot ^= 1;
        kbase = next_base;
        cnt = next_cnt;
    }

    if (valid) {
        const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
        float * op = out + ((size_t) t * n_q_heads + qhead0 + h) * 128 + s * 64;
        const __half2 inv2 = __float2half2_rn(inv);
#pragma unroll
        for (int i = 0; i < 64; i += 4) {
            const float2 a = __half22float2(__hmul2(inv2, o2[i / 2]));
            const float2 b = __half22float2(__hmul2(inv2, o2[i / 2 + 1]));
            *(float4 *) (op + i) = make_float4(a.x, a.y, b.x, b.y);
        }
    }
}

// Split-KV version of the G16 full-attention kernel. Each block processes one
// contiguous key segment; a second kernel combines the softmax partials. This is
// used for short query batches at long context, where the base grid would leave
// most SMs idle (N=1 decode only launches two blocks, N=16 verify eight).
template <int BTQ, int KTB, bool IS_SWA>
__global__ void __launch_bounds__(32 * BTQ, (KTB <= 8 ? 2 : 1)) k_attention_split_g16(
        const float * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
        int N, int n_q_heads, int n_q_heads_per_kv, int n_kv_heads,
        int start_pos, float scale, int tile_tokens, int splits, int capacity, int window) {
    const int qhead0 = blockIdx.x * 16;
    const int tbase = blockIdx.y * tile_tokens;
    const int split = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tid = threadIdx.x;
    const int t = tbase + warp;
    const bool valid = warp < tile_tokens && t < N;
    const int kvhead = qhead0 / n_q_heads_per_kv;
    const int h = lane >> 1;
    const int s = lane & 1;

    int upper = valid ? (start_pos + t) : -1;
    int lower = IS_SWA ? (upper - window + 1 > 0 ? upper - window + 1 : 0) : 0;
    if (!valid) lower = 0;
    int key_start = 0;
    if constexpr (IS_SWA) {
        key_start = start_pos + tbase - window + 1;
        if (key_start < 0) key_start = 0;
    }
    int key_end = start_pos + tbase + tile_tokens - 1;
    if (key_end > start_pos + N - 1) key_end = start_pos + N - 1;
    const int total_keys = key_end - key_start + 1;
    const int per = (total_keys + splits - 1) / splits;
    const int seg_start = key_start + split * per;
    int seg_end = seg_start + per - 1;
    if (seg_end > key_end) seg_end = key_end;
    const bool has_keys = total_keys > 0 && seg_start <= seg_end;

    __shared__ __align__(16) __half sk[2][KTB][144];
    __shared__ __align__(16) __half sv[2][KTB][144];

    __half2 qh[32];
    if (valid) {
        const float * qp = q + ((size_t) t * n_q_heads + qhead0 + h) * 128 + s * 64;
#pragma unroll
        for (int i = 0; i < 64; i += 4) {
            const float4 v = *(const float4 *) (qp + i);
            qh[i / 2 + 0] = __floats2half2_rn(v.x, v.y);
            qh[i / 2 + 1] = __floats2half2_rn(v.z, v.w);
        }
    }

    float m = -INFINITY, lsum = 0.f;
    __half2 o2[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o2[i] = __float2half2_rn(0.f);

    if (has_keys) {
        const size_t slot_stride = (size_t) n_kv_heads * 4 * sizeof(block_q8_0);
        const size_t wrap_bytes = (size_t) capacity * slot_stride;
        const int load_blk = (tid >> 5) & 3;
        const int load_dim = (tid < 128) ? tid : tid - 128;
        int key_slot = IS_SWA ? (seg_start % capacity) : seg_start;
        const uint8_t * cp = (tid < 128 ? kc : vc) +
                             (((size_t) kvhead * 4 + load_blk) * sizeof(block_q8_0)) +
                             (size_t) key_slot * slot_stride;
        const float scale2 = scale * 1.4426950408889634f;
        const int sub = load_dim >> 6;
        const int off = sub * 72 + (load_dim & 63);

        float tmp[KTB];
        int cnt = min(KTB, seg_end - seg_start + 1);
#pragma unroll
        for (int u = 0; u < KTB; ++u) {
            if (u < cnt) {
                tmp[u] = cache_get_ptr(cp, lane);
                cp += slot_stride;
                if constexpr (IS_SWA) {
                    if (++key_slot >= capacity) {
                        key_slot = 0;
                        cp -= wrap_bytes;
                    }
                }
            }
        }
#pragma unroll
        for (int u = 0; u < KTB; ++u) {
            if (u < cnt) {
                if (tid < 128) sk[0][u][off] = __float2half_rn(tmp[u]);
                else sv[0][u][off] = __float2half_rn(tmp[u]);
            }
        }
        __syncthreads();

        int slot = 0;
        int kbase = seg_start;
        for (;;) {
            const int next_base = kbase + KTB;
            const bool has_next = next_base <= seg_end;
            const int next_cnt = has_next ? min(KTB, seg_end - next_base + 1) : 0;
            if (has_next) {
#pragma unroll
                for (int u = 0; u < KTB; ++u) {
                    if (u < next_cnt) {
                        tmp[u] = cache_get_ptr(cp, lane);
                        cp += slot_stride;
                        if constexpr (IS_SWA) {
                            if (++key_slot >= capacity) {
                                key_slot = 0;
                                cp -= wrap_bytes;
                            }
                        }
                    }
                }
            }

            auto process_key = [&](int u) {
                __half2 d2[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) d2[k] = __float2half2_rn(0.f);
#pragma unroll
                for (int i = 0; i < 64; i += 8) {
                    const uint4 kk = *(const uint4 *) &sk[slot][u][s * 72 + i];
                    const __half2 *kp = (const __half2 *) &kk;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        d2[k] = __hfma2(qh[i / 2 + k], kp[k], d2[k]);
                    }
                }
                const __half2 s01 = __hadd2(d2[0], d2[1]);
                const __half2 s23 = __hadd2(d2[2], d2[3]);
                const __half2 ds = __hadd2(s01, s23);
                float dot = __low2float(ds) + __high2float(ds);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                const float sc = dot * scale2;
                if (!__any_sync(0xffffffffu, sc > m)) {
                    const float p = exp2_approx(sc - m);
                    lsum += p;
                    const __half2 p2 = __float2half2_rn(p);
#pragma unroll
                    for (int i = 0; i < 64; i += 8) {
                        const uint4 vv = *(const uint4 *) &sv[slot][u][s * 72 + i];
                        const __half2 *vp = (const __half2 *) &vv;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int q = i / 2 + k;
                            o2[q] = __hfma2(p2, vp[k], o2[q]);
                        }
                    }
                } else {
                    const float nm = fmaxf(m, sc);
                    const float alpha = exp2_approx(m - nm);
                    const float p = exp2_approx(sc - nm);
                    lsum = lsum * alpha + p;
                    const __half2 a2 = __float2half2_rn(alpha);
                    const __half2 p2 = __float2half2_rn(p);
#pragma unroll
                    for (int i = 0; i < 64; i += 8) {
                        const uint4 vv = *(const uint4 *) &sv[slot][u][s * 72 + i];
                        const __half2 *vp = (const __half2 *) &vv;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int q = i / 2 + k;
                            o2[q] = __hfma2(p2, vp[k], __hmul2(a2, o2[q]));
                        }
                    }
                    m = nm;
                }
            };

            const bool full_group = valid && (kbase >= lower) && (kbase + cnt - 1 <= upper);
            if (full_group) {
#pragma unroll
                for (int u = 0; u < KTB; ++u) {
                    if (u >= cnt) break;
                    process_key(u);
                }
            } else {
#pragma unroll
                for (int u = 0; u < KTB; ++u) {
                    if (u >= cnt) break;
                    const int kp = kbase + u;
                    if (valid && kp >= lower && kp <= upper) process_key(u);
                }
            }

            if (!has_next) break;
#pragma unroll
            for (int u = 0; u < KTB; ++u) {
                if (u < next_cnt) {
                    if (tid < 128) sk[slot ^ 1][u][off] = __float2half_rn(tmp[u]);
                    else sv[slot ^ 1][u][off] = __float2half_rn(tmp[u]);
                }
            }
            __syncthreads();
            slot ^= 1;
            kbase = next_base;
            cnt = next_cnt;
        }
    }

    if (valid) {
        const int node = (int) (((size_t) (t * n_q_heads + qhead0 + h)) * splits + split);
        float * op = g_split_o + (size_t) node * 128 + s * 64;
#pragma unroll
        for (int i = 0; i < 64; i += 4) {
            const float2 a = __half22float2(o2[i / 2]);
            const float2 b = __half22float2(o2[i / 2 + 1]);
            *(float4 *) (op + i) = make_float4(a.x, a.y, b.x, b.y);
        }
        if (s == 0) {
            g_split_ml[(size_t) node * 2 + 0] = m;
            g_split_ml[(size_t) node * 2 + 1] = lsum;
        }
    }
}

__global__ void __launch_bounds__(128) k_attention_split_merge(
        float * __restrict__ out, int N, int n_q_heads, int splits) {
    const int node0 = blockIdx.x;
    if (node0 >= N * n_q_heads) return;
    const int d = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < splits; ++s) {
        const int node = node0 * splits + s;
        const float l = g_split_ml[(size_t) node * 2 + 1];
        if (l > 0.f) M = fmaxf(M, g_split_ml[(size_t) node * 2]);
    }
    if (M == -INFINITY) {
        out[(size_t) node0 * 128 + d] = 0.f;
        return;
    }
    float sum = 0.f, acc = 0.f;
    for (int s = 0; s < splits; ++s) {
        const int node = node0 * splits + s;
        const float l = g_split_ml[(size_t) node * 2 + 1];
        if (l <= 0.f) continue;
        const float alpha = exp2_approx(g_split_ml[(size_t) node * 2] - M);
        sum += l * alpha;
        acc += g_split_o[(size_t) node * 128 + d] * alpha;
    }
    out[(size_t) node0 * 128 + d] = sum > 0.f ? acc / sum : 0.f;
}

} // namespace

void kv_cache_store(const KVCacheView & cache, const float * k, const float * v, int N, int start_pos) {
    if (N <= 0) return;
    if (cache.head_dim != 128 || cache.n_kv_heads <= 0) throw std::runtime_error("kv_cache_store: bad geometry");
    if (cache.capacity <= 0) throw std::runtime_error("kv_cache_store: zero capacity");
    if (!cache.is_swa && start_pos + N > cache.capacity) {
        throw std::runtime_error("kv_cache_store: full-layer cache overflow");
    }
    const unsigned blocks = (unsigned) (N * cache.n_kv_heads * 2);
    k_kv_store<<<blocks, 128>>>(k, v, cache.k, cache.v, N, cache.n_kv_heads,
                                cache.head_dim, start_pos, cache.capacity, cache.is_swa ? 1 : 0, 0);
    ck(cudaGetLastError(), "k_kv_store");
}

void kv_cache_store_rot(const KVCacheView & cache, const float * k, const float * v, int N, int start_pos) {
    if (N <= 0) return;
    if (cache.head_dim != 128 || cache.n_kv_heads <= 0) throw std::runtime_error("kv_cache_store_rot: bad geometry");
    if (cache.capacity <= 0) throw std::runtime_error("kv_cache_store_rot: zero capacity");
    if (!cache.is_swa && start_pos + N > cache.capacity) {
        throw std::runtime_error("kv_cache_store_rot: full-layer cache overflow");
    }
    const unsigned blocks = (unsigned) (N * cache.n_kv_heads * 2);
    k_kv_store<<<blocks, 128>>>(k, v, cache.k, cache.v, N, cache.n_kv_heads,
                                cache.head_dim, start_pos, cache.capacity, cache.is_swa ? 1 : 0, 1);
    ck(cudaGetLastError(), "k_kv_store_rot");
}

void attention_prefill(const float * q, const KVCacheView & cache, float * out, int N,
                       int n_q_heads, int start_pos, int window, float scale) {
    if (N <= 0) return;
    if (cache.head_dim != 128 || cache.n_kv_heads <= 0) throw std::runtime_error("attention_prefill: bad geometry");
    if (n_q_heads % cache.n_kv_heads != 0) throw std::runtime_error("attention_prefill: bad GQA geometry");
    if (cache.is_swa && window <= 0) throw std::runtime_error("attention_prefill: bad SWA window");
    if (!cache.is_swa && start_pos + N > cache.capacity) throw std::runtime_error("attention_prefill: full-layer cache overflow");
    const int group = n_q_heads / cache.n_kv_heads;
    int gqa = (group % 8 == 0) ? 8 : ((group % 4 == 0) ? 4 : ((group % 2 == 0) ? 2 : 1));
    if (const char * e = std::getenv("MUSE_ATTN_GQA")) {
        const int v = std::atoi(e);
        if (v == 1 || v == 2 || v == 4 || v == 8) {
            if (group % v != 0) throw std::runtime_error("attention_prefill: bad MUSE_ATTN_GQA");
            gqa = v;
        }
    }
    int btq = 8;
    if (const char * e = std::getenv("MUSE_ATTN_BTQ")) {
        const int v = std::atoi(e);
        if (v == 8 || v == 16) btq = v;
    }
    if (gqa != 8) btq = 8;
    int ktb = 16;
    if (const char * e = std::getenv("MUSE_ATTN_KTB")) {
        const int v = std::atoi(e);
        if (v == 1 || v == 2 || v == 4 || v == 8 || v == 16 || v == 24 || v == 32) ktb = v;
    }
    const bool use_g8 = [] {
        const char * e = std::getenv("MUSE_ATTN_G8");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool use_g16 = false;
    if (gqa == 8 && btq == 8 && use_g8 && (group % 16 == 0)) {
        const char * e = std::getenv("MUSE_ATTN_G16");
        use_g16 = e == nullptr || std::atoi(e) != 0;
    }
    if (ktb > 8 && !use_g16) ktb = 8;
    if (use_g16 && !cache.is_swa && N == 128 && std::getenv("MUSE_ATTN_KTB") == nullptr) {
        ktb = 24;
    }
    int g16_tt = 8;
    if (use_g16) {
        if (N <= 128) g16_tt = (start_pos >= 80000) ? 6 : 5;
        else if (N <= 256) g16_tt = 6;
        else if (N <= 384) g16_tt = 7;
        else g16_tt = 7;
        if (const char * e = std::getenv("MUSE_ATTN_TT")) {
            const int v = std::atoi(e);
            if (v >= 1 && v <= 8) g16_tt = v;
        }
    }
    const dim3 grid((unsigned) (use_g16 ? n_q_heads / 16 : n_q_heads / gqa),
                    (unsigned) ((N + (use_g16 ? g16_tt : btq) - 1) / (use_g16 ? g16_tt : btq)));
    int split_blocks = 56;
    if (const char * e = std::getenv("MUSE_ATTN_SPLIT_BLOCKS")) {
        const int v = std::atoi(e);
        if (v > 0) split_blocks = v;
    }
    int split_min_ctx = 128;
    if (const char * e = std::getenv("MUSE_ATTN_SPLIT_MIN_CTX")) {
        const int v = std::atoi(e);
        if (v >= 0) split_min_ctx = v;
    }
    bool split_enabled = true;
    if (const char * e = std::getenv("MUSE_ATTN_SPLIT")) {
        split_enabled = std::atoi(e) != 0;
    }
    int swa_split_min_ctx = 128;
    if (const char * e = std::getenv("MUSE_ATTN_SWA_SPLIT_MIN_CTX")) {
        const int v = std::atoi(e);
        if (v >= 0) swa_split_min_ctx = v;
    }
    bool swa_split_enabled = true;
    if (const char * e = std::getenv("MUSE_ATTN_SWA_SPLIT")) {
        swa_split_enabled = std::atoi(e) != 0;
    }
#define MUSE_LAUNCH_ATTN(G, BTQ_, KTB_) \
    k_attention_prefill<G, BTQ_, KTB_, false><<<grid, 32 * BTQ_>>>( \
        q, cache.k, cache.v, out, N, n_q_heads, group, cache.n_kv_heads, \
        start_pos, cache.capacity, window, cache.is_swa ? 1 : 0, scale)
#define MUSE_LAUNCH_ATTN_G8(BTQ_, KTB_) \
    k_attention_prefill_g8<BTQ_, KTB_><<<grid, 32 * BTQ_>>>( \
        q, cache.k, cache.v, out, N, n_q_heads, group, cache.n_kv_heads, \
        start_pos, cache.capacity, window, cache.is_swa ? 1 : 0, scale)
#define MUSE_LAUNCH_ATTN_G16(BTQ_, KTB_, SWA_) \
    k_attention_prefill_g16<BTQ_, KTB_, SWA_><<<grid, 32 * BTQ_>>>( \
        q, cache.k, cache.v, out, N, n_q_heads, group, cache.n_kv_heads, \
        start_pos, cache.capacity, window, cache.is_swa ? 1 : 0, scale, g16_tt)
    if (gqa == 8) {
        if (btq == 16) {
            if (!use_g8) {
                MUSE_LAUNCH_ATTN(8, 16, 1);
            } else if (ktb == 8) {
                MUSE_LAUNCH_ATTN_G8(16, 8);
            } else if (ktb == 4) {
                MUSE_LAUNCH_ATTN_G8(16, 4);
            } else if (ktb == 2) {
                MUSE_LAUNCH_ATTN_G8(16, 2);
            } else {
                MUSE_LAUNCH_ATTN_G8(16, 1);
            }
        } else if (!use_g8) {
            if (ktb == 8) MUSE_LAUNCH_ATTN(8, 8, 8);
            else if (ktb == 4) MUSE_LAUNCH_ATTN(8, 8, 4);
            else if (ktb == 2) MUSE_LAUNCH_ATTN(8, 8, 2);
            else MUSE_LAUNCH_ATTN(8, 8, 1);
        } else if (use_g16) {
            bool split_launched = false;
            if (split_enabled && (cache.is_swa ? swa_split_enabled : true) && ktb == 16 &&
                start_pos + N >= (cache.is_swa ? swa_split_min_ctx : split_min_ctx)) {
                int split_tt = g16_tt;
                const bool tt_fixed = std::getenv("MUSE_ATTN_TT") != nullptr;
                if (!tt_fixed) {
                    double best_cost = 1e30;
                    for (int tt = 1; tt <= 8; ++tt) {
                        const int ytiles = (N + tt - 1) / tt;
                        const int base = (n_q_heads / 16) * ytiles;
                        const int sp = base > 0 ? split_blocks / base : 1;
                        if (sp < 2) continue;
                        if ((long long) N * n_q_heads * sp > kSplitNodes) continue;
                        const int max_valid = tt < N ? tt : N;
                        const double cost = (double) max_valid / (double) sp;
                        if (cost < best_cost - 1e-9 ||
                            (cost <= best_cost + 1e-9 && tt > split_tt)) {
                            best_cost = cost;
                            split_tt = tt;
                        }
                    }
                }
                const int ytiles = (N + split_tt - 1) / split_tt;
                const int base_blocks = (n_q_heads / 16) * ytiles;
                const int splits = base_blocks > 0 ? split_blocks / base_blocks : 1;
                const long long nodes = (long long) N * n_q_heads * splits;
                if (splits > 1 && nodes <= kSplitNodes) {
                    const dim3 sgrid((unsigned) (n_q_heads / 16),
                                     (unsigned) ytiles,
                                     (unsigned) splits);
                    if (cache.is_swa) {
                        k_attention_split_g16<8, 16, true><<<sgrid, 32 * 8>>>(
                            q, cache.k, cache.v, N, n_q_heads, group, cache.n_kv_heads,
                            start_pos, scale, split_tt, splits, cache.capacity, window);
                    } else {
                        k_attention_split_g16<8, 16, false><<<sgrid, 32 * 8>>>(
                            q, cache.k, cache.v, N, n_q_heads, group, cache.n_kv_heads,
                            start_pos, scale, split_tt, splits, cache.capacity, window);
                    }
                    k_attention_split_merge<<<(unsigned) (N * n_q_heads), 128>>>(
                        out, N, n_q_heads, splits);
                    ck(cudaGetLastError(), "k_attention_split_g16");
                    split_launched = true;
                }
            }
            if (!split_launched) {
                if (ktb == 32) {
                    if (cache.is_swa) MUSE_LAUNCH_ATTN_G16(8, 32, true);
                    else MUSE_LAUNCH_ATTN_G16(8, 32, false);
                } else if (ktb == 24) {
                    if (cache.is_swa) MUSE_LAUNCH_ATTN_G16(8, 24, true);
                    else MUSE_LAUNCH_ATTN_G16(8, 24, false);
                } else if (ktb == 16) {
                    if (cache.is_swa) MUSE_LAUNCH_ATTN_G16(8, 16, true);
                    else MUSE_LAUNCH_ATTN_G16(8, 16, false);
                } else if (ktb == 8) {
                    if (cache.is_swa) MUSE_LAUNCH_ATTN_G16(8, 8, true);
                    else MUSE_LAUNCH_ATTN_G16(8, 8, false);
                } else if (ktb == 4) {
                    if (cache.is_swa) MUSE_LAUNCH_ATTN_G16(8, 4, true);
                    else MUSE_LAUNCH_ATTN_G16(8, 4, false);
                } else if (ktb == 2) {
                    if (cache.is_swa) MUSE_LAUNCH_ATTN_G16(8, 2, true);
                    else MUSE_LAUNCH_ATTN_G16(8, 2, false);
                } else {
                    if (cache.is_swa) MUSE_LAUNCH_ATTN_G16(8, 1, true);
                    else MUSE_LAUNCH_ATTN_G16(8, 1, false);
                }
            }
        } else if (ktb == 8) {
            MUSE_LAUNCH_ATTN_G8(8, 8);
        } else if (ktb == 4) {
            MUSE_LAUNCH_ATTN_G8(8, 4);
        } else if (ktb == 2) {
            MUSE_LAUNCH_ATTN_G8(8, 2);
        } else {
            MUSE_LAUNCH_ATTN_G8(8, 1);
        }
    } else if (gqa == 4) {
        MUSE_LAUNCH_ATTN(4, 8, 1);
    } else if (gqa == 2) {
        MUSE_LAUNCH_ATTN(2, 8, 1);
    } else {
        MUSE_LAUNCH_ATTN(1, 8, 1);
    }
#undef MUSE_LAUNCH_ATTN
#undef MUSE_LAUNCH_ATTN_G8
#undef MUSE_LAUNCH_ATTN_G16
    ck(cudaGetLastError(), "k_attention_prefill");
}

// Split-KV noncausal GQA4 half2 kernel for the DFlash2 drafter.
template <int BTQ, int KTB>
__global__ void __launch_bounds__(32 * BTQ) k_attention_split_noncausal_g4_h2(
        const float * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
        float * __restrict__ out, int N, int n_q_heads, int n_kv_heads,
        int start_pos, int capacity, int window, int is_swa, float scale, int splits) {
    const int qhead0 = blockIdx.x * 4;
    const int tbase = blockIdx.y * BTQ;
    const int split = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tid = threadIdx.x;
    const int t = tbase + warp;
    const bool valid = t < N;
    const int kvhead = qhead0 / 4;
    const int h = lane >> 3;
    const int s = lane & 7;

    const int upper = valid ? (start_pos + N - 1) : -1;
    int lower = 0;
    if (valid && is_swa) {
        lower = start_pos + t - window + 1;
        if (lower < 0) lower = 0;
    }
    int key_start = 0;
    if (is_swa) {
        key_start = start_pos + tbase - window + 1;
        if (key_start < 0) key_start = 0;
    }
    const int key_end = start_pos + N - 1;
    const int total_keys = key_end - key_start + 1;
    const int per = (total_keys + splits - 1) / splits;
    const int seg_start = key_start + split * per;
    int seg_end = seg_start + per - 1;
    if (seg_end > key_end) seg_end = key_end;
    const bool has_keys = total_keys > 0 && seg_start <= seg_end;

    __shared__ __align__(16) __half sk[2][KTB][128];
    __shared__ __align__(16) __half sv[2][KTB][128];

    __half2 qh[8];
    if (valid) {
        const float * qp = q + ((size_t) t * n_q_heads + qhead0 + h) * 128 + s * 16;
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            const float4 v = *(const float4 *) (qp + i);
            qh[i / 2 + 0] = __floats2half2_rn(v.x, v.y);
            qh[i / 2 + 1] = __floats2half2_rn(v.z, v.w);
        }
    }

    float m = -INFINITY, lsum = 0.f;
    __half2 o2[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o2[i] = __float2half2_rn(0.f);

    if (has_keys) {
        const size_t slot_stride = (size_t) n_kv_heads * 4 * sizeof(block_q8_0);
        const size_t wrap_bytes = (size_t) capacity * slot_stride;
        const int load_blk = (tid >> 5) & 3;
        const int load_dim = (tid < 128) ? tid : tid - 128;
        int key_slot = is_swa ? (seg_start % capacity) : seg_start;
        const uint8_t * cp = (tid < 128 ? kc : vc) +
                             (((size_t) kvhead * 4 + load_blk) * sizeof(block_q8_0)) +
                             (size_t) key_slot * slot_stride;
        const float scale2 = scale * 1.4426950408889634f;

        int cnt = min(KTB, seg_end - seg_start + 1);
        const int p0 = key_slot;
        (void) p0;
        float tmp[KTB];
#pragma unroll
        for (int u = 0; u < KTB; ++u) {
            if (u < cnt) {
                tmp[u] = cache_get_ptr(cp, lane);
                cp += slot_stride;
                if (is_swa && ++key_slot >= capacity) {
                    key_slot = 0;
                    cp -= wrap_bytes;
                }
            }
        }
#pragma unroll
        for (int u = 0; u < KTB; ++u) {
            if (u < cnt) {
                if (tid < 128) sk[0][u][load_dim] = __float2half_rn(tmp[u]);
                else sv[0][u][load_dim] = __float2half_rn(tmp[u]);
            }
        }
        __syncthreads();

        int slot = 0;
        int kbase = seg_start;
        for (;;) {
            const int next_base = kbase + KTB;
            const bool has_next = next_base <= seg_end;
            const int next_cnt = has_next ? min(KTB, seg_end - next_base + 1) : 0;
            if (has_next) {
#pragma unroll
                for (int u = 0; u < KTB; ++u) {
                    if (u < next_cnt) {
                        tmp[u] = cache_get_ptr(cp, lane);
                        cp += slot_stride;
                        if (is_swa && ++key_slot >= capacity) {
                            key_slot = 0;
                            cp -= wrap_bytes;
                        }
                    }
                }
            }

            auto process_key = [&](int u) {
                __half2 d2[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) d2[k] = __float2half2_rn(0.f);
#pragma unroll
                for (int i = 0; i < 16; i += 8) {
                    const uint4 kk = *(const uint4 *) &sk[slot][u][s * 16 + i];
                    const __half2 *kp = (const __half2 *) &kk;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        d2[k] = __hfma2(qh[i / 2 + k], kp[k], d2[k]);
                    }
                }
                const __half2 ds = __hadd2(__hadd2(d2[0], d2[1]), __hadd2(d2[2], d2[3]));
                float dot = __low2float(ds) + __high2float(ds);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                const float sc = dot * scale2;
                if (!__any_sync(0xffffffffu, sc > m)) {
                    const float p = exp2_approx(sc - m);
                    lsum += p;
                    const __half2 p2 = __float2half2_rn(p);
#pragma unroll
                    for (int i = 0; i < 16; i += 8) {
                        const uint4 vv = *(const uint4 *) &sv[slot][u][s * 16 + i];
                        const __half2 *vp = (const __half2 *) &vv;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int qi = i / 2 + k;
                            o2[qi] = __hfma2(p2, vp[k], o2[qi]);
                        }
                    }
                } else {
                    const float nm = fmaxf(m, sc);
                    const float alpha = exp2_approx(m - nm);
                    const float p = exp2_approx(sc - nm);
                    lsum = lsum * alpha + p;
                    const __half2 a2 = __float2half2_rn(alpha);
                    const __half2 p2 = __float2half2_rn(p);
#pragma unroll
                    for (int i = 0; i < 16; i += 8) {
                        const uint4 vv = *(const uint4 *) &sv[slot][u][s * 16 + i];
                        const __half2 *vp = (const __half2 *) &vv;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int qi = i / 2 + k;
                            o2[qi] = __hfma2(p2, vp[k], __hmul2(a2, o2[qi]));
                        }
                    }
                    m = nm;
                }
            };

            const bool full_group = valid && (kbase >= lower) && (kbase + cnt - 1 <= upper);
            if (full_group) {
#pragma unroll
                for (int u = 0; u < KTB; ++u) {
                    if (u >= cnt) break;
                    process_key(u);
                }
            } else {
#pragma unroll
                for (int u = 0; u < KTB; ++u) {
                    if (u >= cnt) break;
                    const int kp = kbase + u;
                    if (valid && kp >= lower && kp <= upper) process_key(u);
                }
            }

            if (!has_next) break;
#pragma unroll
            for (int u = 0; u < KTB; ++u) {
                if (u < next_cnt) {
                    if (tid < 128) sk[slot ^ 1][u][load_dim] = __float2half_rn(tmp[u]);
                    else sv[slot ^ 1][u][load_dim] = __float2half_rn(tmp[u]);
                }
            }
            __syncthreads();
            slot ^= 1;
            kbase = next_base;
            cnt = next_cnt;
        }
    }

    if (valid) {
        const int node = (int) (((size_t) (t * n_q_heads + qhead0 + h)) * splits + split);
        float * op = g_split_o + (size_t) node * 128 + s * 16;
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
            const float2 a = __half22float2(o2[i / 2]);
            const float2 b = __half22float2(o2[i / 2 + 1]);
            *(float4 *) (op + i) = make_float4(a.x, a.y, b.x, b.y);
        }
        if (s == 0) {
            g_split_ml[(size_t) node * 2 + 0] = m;
            g_split_ml[(size_t) node * 2 + 1] = lsum;
        }
    }
}

void attention_prefill_noncausal(const float * q, const KVCacheView & cache, float * out, int N,
                                 int n_q_heads, int start_pos, int window, float scale) {
    if (N <= 0 || n_q_heads <= 0 || (n_q_heads & 3) != 0) {
        throw std::runtime_error("attention_prefill_noncausal: unsupported geometry");
    }
    const int group = n_q_heads / cache.n_kv_heads;
    if (group != 4) throw std::runtime_error("attention_prefill_noncausal: expected GQA4");
    constexpr int BTQ = 8;
    const dim3 grid((unsigned) (n_q_heads / 4), (unsigned) ((N + BTQ - 1) / BTQ));
    int nktb = (start_pos + N >= 1024) ? 24 : 1;
    if (const char * e = std::getenv("MUSE_ATTN_NONCAUSAL_KTB")) {
        const int v = std::atoi(e);
        if (v == 1 || v == 16 || v == 24 || v == 32) nktb = v;
    }
    bool nsplit = true;
    if (const char * e = std::getenv("MUSE_ATTN_NONCAUSAL_SPLIT")) {
        nsplit = std::atoi(e) != 0;
    }
    int nsplits = 3;
    if (const char * e = std::getenv("MUSE_ATTN_NONCAUSAL_SPLITS")) {
        const int v = std::atoi(e);
        if (v >= 2 && v <= 4) nsplits = v;
    }
    if (nsplit && nktb == 24 && start_pos + N >= 1024 &&
        (long long) N * n_q_heads * nsplits <= kSplitNodes) {
        const dim3 sgrid((unsigned) (n_q_heads / 4),
                         (unsigned) ((N + BTQ - 1) / BTQ),
                         (unsigned) nsplits);
        k_attention_split_noncausal_g4_h2<BTQ, 24><<<sgrid, 32 * BTQ>>>(
            q, cache.k, cache.v, out, N, n_q_heads, cache.n_kv_heads,
            start_pos, cache.capacity, window, cache.is_swa ? 1 : 0, scale, nsplits);
        k_attention_split_merge<<<(unsigned) (N * n_q_heads), 128>>>(
            out, N, n_q_heads, nsplits);
        ck(cudaGetLastError(), "k_attention_split_noncausal_g4_h2");
        return;
    }
    if (nktb == 1) {
        k_attention_prefill<4, BTQ, 1, true><<<grid, 32 * BTQ>>>(
            q, cache.k, cache.v, out, N, n_q_heads, group, cache.n_kv_heads,
            start_pos, cache.capacity, window, cache.is_swa ? 1 : 0, scale);
    } else if (nktb == 24) {
        k_attention_prefill<4, BTQ, 24, true><<<grid, 32 * BTQ>>>(
            q, cache.k, cache.v, out, N, n_q_heads, group, cache.n_kv_heads,
            start_pos, cache.capacity, window, cache.is_swa ? 1 : 0, scale);
    } else if (nktb == 32) {
        k_attention_prefill<4, BTQ, 32, true><<<grid, 32 * BTQ>>>(
            q, cache.k, cache.v, out, N, n_q_heads, group, cache.n_kv_heads,
            start_pos, cache.capacity, window, cache.is_swa ? 1 : 0, scale);
    } else {
        k_attention_prefill<4, BTQ, 16, true><<<grid, 32 * BTQ>>>(
            q, cache.k, cache.v, out, N, n_q_heads, group, cache.n_kv_heads,
            start_pos, cache.capacity, window, cache.is_swa ? 1 : 0, scale);
    }
    ck(cudaGetLastError(), "k_attention_prefill_noncausal");
}

} // namespace muse
