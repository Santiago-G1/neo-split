// Project Neo: the decode hc chain in one persistent launch (round 7, SOLO_HC_TAIL).
//
// Replaces k_hc_post_norm (or k_hc_norm) + the down_inject matvec (k_q8l_mv1<2,2>, split-K P = 8) + k_q8l_hc_up_mix
// for windows of T <= 8 tokens: one block per SM, three phases separated by grid barriers:
//   A  blocks 0..4T-1: res[t][s] += out[t] * 2 sigmoid(inject[t][s]) (mode 2), xn = rms_norm(res) * w (modes 1, 2)
//   B  warp u < 130 * 8: rows 2g, 2g+1 of down_inject, 512-value chunks 2p, 2p+1, all T columns -> part[p][t][row]
//   C  warp u < 1024: lo = silu(sum_p part / 4), inject = sum_p part[256 + s] / 4, gate = up . lo, mixed = mean_s xn
//      * sigmoid(gate) for output columns 2u, 2u+1 of every token
// Every warp issues its weight loads for B and C before phase A, so the 4.5 MB of weights stream in while the
// residual update and the norm run. Arithmetic per output is the same expression sequence as the three kernels at
// T = 1 (bit-identical); for T > 1 the down_inject sums follow the T = 1 grouping per column (the separate path used
// the generic multi-column matvec): an fp32 regrouping.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "q8l.cuh"
#include "dot.cuh"

namespace solo {
namespace hct {
__device__ __forceinline__ uint32_t __reduce_xor_sync_fallback(uint32_t a) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a ^= __shfl_xor_sync(0xffffffffu, a, o);
    return a;
}
#ifdef HCT_TS
__device__ unsigned long long g_ts[64 * 8];
__device__ __forceinline__ void ts_(int k) {
    if (threadIdx.x == 0) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        g_ts[blockIdx.x * 8 + k] = t;
    }
}
#define TS(k) ts_(k)
#else
#define TS(k)
#endif

constexpr int E = 2048, NLO = 256, KDI = 4 * E, P = 8, NWARP = 20, NTHR = NWARP * 32;

__device__ __forceinline__ float sigm_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float wsum_(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ unsigned long long ld_vol(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}
// grid barrier: all blocks resident (grid = SM count, one block per SM); the counter only grows (64 bits)
__device__ __forceinline__ void gbar(unsigned long long* ctr) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned long long nb = gridDim.x;
        const unsigned long long old = atomicAdd(ctr, 1ull);
        const unsigned long long target = (old / nb + 1) * nb;
        while (ld_vol(ctr) < target) {
        }
        __threadfence();
    }
    __syncthreads();
}
// the 512-thread block_sum of ops.cu, with warps 16+ of this block contributing nothing (same additions)
__device__ __forceinline__ float bsum512(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = wsum_(v);
    __syncthreads();
    if (lane == 0 && w < 16) sh[w] = v;
    __syncthreads();
    v = lane < 16 ? sh[lane] : 0.f;
    return wsum_(v);
}
__device__ __forceinline__ void x16l1(const float* p, float (&xv)[16]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = __ldg((const float4*)p + i);  // L1: xn is final after barrier 1 (fence invalidates L1)
        xv[4 * i] = v.x;
        xv[4 * i + 1] = v.y;
        xv[4 * i + 2] = v.z;
        xv[4 * i + 3] = v.w;
    }
}

// One Q6_K row of K = 256 (one 210-byte block) per lane: 8 values and their block scale.
struct Q6Kw {
    uint32_t w0, w1;
    float d;
};
__device__ __forceinline__ Q6Kw q6k_load(const uint8_t* __restrict__ b, int lane) {
    const int ip = lane / 16, qq = (lane % 16) / 4, l = (lane % 4) * 8;
    const uint8_t* ql = b + 64 * ip + (qq & 1) * 32 + l;
    const uint8_t* qh = b + 128 + 32 * ip + l;
    const int8_t sc = (int8_t)b[192 + 8 * ip + 2 * qq + l / 16];
    Q6Kw w;
    w.d = __half2float(*(const half*)(b + 208)) * sc;
    uint32_t w0 = ld32u(ql), w1 = ld32u(ql + 4);
    if (qq >= 2) {
        w0 >>= 4;
        w1 >>= 4;
    }
    const int sh = 2 * qq;
    w.w0 = (w0 & 0x0F0F0F0Fu) | (((ld32u(qh) >> sh) & 0x03030303u) << 4);
    w.w1 = (w1 & 0x0F0F0F0Fu) | (((ld32u(qh + 4) >> sh) & 0x03030303u) << 4);
    return w;
}
__device__ __forceinline__ float q6k_dot(const Q6Kw& w, const float (&x)[8]) {
    float xv[1][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) xv[0][i] = x[i];
    float sq[1];
    qdot8<1>(w.w0, w.w1, MAGIC + 32.0f, xv, sq);
    return w.d * sq[0];
}

// Q6H: two consecutive rows (2p, 2p+1) of a 256-value Q6_K matrix in one HC_Q6H_PAIR_BYTES block.
// bytes [0,512): lane l, 16 bytes = row0 8 quant bytes then row1 8; [512,576): lane scales (row0,row1);
// [576,580): the two row d halves. Per-lane quants/scales/d are the same as q6k_load -> bit-identical.
constexpr int Q6H_PAIR = HC_Q6H_PAIR_BYTES;
constexpr int T_Q6H = 200;
__device__ __forceinline__ void q6h_load(const uint8_t* base, int lane, Q6Kw& a, Q6Kw& b) {
    const uint4 v = *(const uint4*)(base + 16 * lane);
    const uint16_t sc = *(const uint16_t*)(base + 512 + 2 * lane);
    const float d0 = __half2float(__ushort_as_half(*(const uint16_t*)(base + 576))) * (float)(int)(int8_t)(sc & 0xff);
    const float d1 = __half2float(__ushort_as_half(*(const uint16_t*)(base + 578))) * (float)(int)(int8_t)(sc >> 8);
    a.w0 = v.x; a.w1 = v.y; a.d = d0;
    b.w0 = v.z; b.w1 = v.w; b.d = d1;
}

// mode 0: xn already holds the norm; 1: xn = norm(res); 2: post then norm. nr = 260 (inject rows) or 256.
// UW is the up-projection type: T_Q8L (the original path) or T_Q6_K (the quantized model's hc up weights).
template <int NT, int UW>
__global__ void __launch_bounds__(NTHR, 1)
    k_hc_tail(const uint8_t* __restrict__ Wdi, size_t rbdi, const uint8_t* __restrict__ Wup, size_t rbup,
              float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ inject_in,
              const float* __restrict__ nw, float* __restrict__ xn, float* __restrict__ part,
              float* __restrict__ mixed, float* __restrict__ inject_out, int mode, int nr, float eps,
              unsigned long long* __restrict__ bar) {
    __shared__ float sh[32];
    __shared__ __align__(16) float lo[NT][NLO];
    __shared__ __align__(16) float xs[2][NT < 4 ? NT : 4][1024];
    TS(0);
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * NWARP + (threadIdx.x >> 5);
    const int ng = (nr + 1) / 2;
    const bool hasB = gw < ng * P;
    const int gwb = min(gw, ng * P - 1);
    const int pB = gwb / ng, gB = gwb % ng;
    const bool hasC = gw < E / 2;
    const int i0 = min(gw, E / 2 - 1) * 2, hf = lane >> 4;
    // phase A's inputs first (blocks past 4T read block 0's rows, unused), so A does not wait for the weights
    const bool isA = mode && blockIdx.x < NT * 4;
    const int ts = isA ? blockIdx.x : 0, t_a = ts / 4, s_a = ts % 4;
    float* xa = res + (size_t)ts * E;
    const float* oa = out + (size_t)t_a * E;
    const float wi = mode == 2 ? sigm_(inject_in[t_a * 4 + s_a]) * 2.0f : 0.f;
    float v[4];
    if (threadIdx.x < 512) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = threadIdx.x + 512 * k;
            v[k] = mode == 2 ? xa[i] + oa[i] * wi : xa[i];
        }
    }
    Q8Lw wb[2][2];
    Q8Lw wc8[2][2];
    Q6Kw wc6[4][2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 2; ++r) q8l_load(Wdi + (size_t)min(gB * 2 + r, nr - 1) * rbdi, pB * 2 + k, lane, wb[k][r]);
    auto loadC = [&]() {
        if constexpr (UW == T_Q8L) {
#pragma unroll
            for (int cc = 0; cc < 2; ++cc)
#pragma unroll
                for (int k = 0; k < 2; ++k)
                    q8l_load256(Wup + (size_t)((hf + 2 * k) * E + min(i0 + cc, E - 1)) * rbup, lane, wc8[cc][k]);
        } else if constexpr (UW == T_Q6H) {
#pragma unroll
            for (int s = 0; s < 4; ++s)
                q6h_load(Wup + (size_t)((size_t)s * (E / 2) + min(i0 / 2, E / 2 - 1)) * Q6H_PAIR, lane, wc6[s][0], wc6[s][1]);
        } else {
#pragma unroll
            for (int s = 0; s < 4; ++s)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc)
                    wc6[s][cc] = q6k_load(Wup + (size_t)(s * E + min(i0 + cc, E - 1)) * rbup, lane);
        }
    };
#ifndef HCT_CMODE
#define HCT_CMODE 0
#endif
    // when the up weights are requested: T = 1 at the start; T > 1 (registers) after barrier 1 (CMODE 1) or phase B (0)
    constexpr bool CEARLY = false;
    if (CEARLY) loadC();

    // ---- A
    if (isA) {
        float ss = 0.f;
        if (threadIdx.x < 512) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (mode == 2) xa[threadIdx.x + 512 * k] = v[k];
                ss += v[k] * v[k];
            }
        }
        ss = bsum512(ss, sh);
        const float scale = rsqrtf(ss / E + eps);
        const float* ws = nw + (size_t)s_a * E;
        float* o = xn + (size_t)ts * E;
        if (threadIdx.x < 512) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + 512 * k;
                o[i] = (v[k] * scale) * ws[i];
            }
        }
    }
    TS(1);
    gbar(bar);
    TS(2);
    if (!CEARLY && HCT_CMODE == 1) loadC();

    // ---- B: the block's warps need at most two chunk pairs (pB, pB + 1); stage them for up to 4 columns at a time
    const int pb0 = (blockIdx.x * NWARP) / ng;
#pragma unroll
    for (int t0 = 0; t0 < NT; t0 += 4) {
        constexpr int NC = NT < 4 ? NT : 4;
        const int nt = NT - t0 < NC ? NT - t0 : NC;
        for (int idx = threadIdx.x; idx < 2 * nt * 256; idx += NTHR) {
            const int slot = idx / (nt * 256), rem = idx % (nt * 256), c = rem / 256, q = rem % 256;
            const int pp = pb0 + slot;
            if (pp < P)
                *(float4*)&xs[slot][c][4 * q] = __ldcg((const float4*)(xn + (size_t)(t0 + c) * KDI + 1024 * pp) + q);
        }
        __syncthreads();
        if (hasB) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < nt) {
                    const float* xr = &xs[pB - pb0][c][0];
                    float acc[2] = {0.f, 0.f};
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        float xv[16];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float4 v = *(const float4*)(xr + 512 * k + 16 * lane + 4 * i);
                            xv[4 * i] = v.x;
                            xv[4 * i + 1] = v.y;
                            xv[4 * i + 2] = v.z;
                            xv[4 * i + 3] = v.w;
                        }
#pragma unroll
                        for (int r = 0; r < 2; ++r) acc[r] += q8l_dot(wb[k][r], xv);
                    }
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const float v = wsum_(acc[r]);
                        const int row = gB * 2 + r;
                        if (lane == 0 && row < nr) part[((size_t)pB * NT + t0 + c) * nr + row] = v;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!CEARLY && HCT_CMODE == 0) loadC();
    // the epilogue's xn values (final since barrier 1): value v = 8 t + 2 s + cc in lane v % 32, slot v / 32
    constexpr int NQ = (8 * NT + 31) / 32;
    float xq[NQ];
    if constexpr (UW == T_Q8L) {
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            const int v = 32 * j + lane, t = min(v / 8, NT - 1), sq = (v % 8) / 2, cq = v % 2;
            xq[j] = __ldcg(xn + (size_t)t * 4 * E + sq * E + i0 + cq);
        }
    }
    TS(3);
    gbar(bar);
    TS(4);

    // ---- C
    for (int idx = threadIdx.x; idx < NT * NLO; idx += NTHR) {
        const int t = idx / NLO, j = idx % NLO;
        float pv[P];
#pragma unroll
        for (int p = 0; p < P; ++p) pv[p] = __ldcg(part + ((size_t)p * NT + t) * nr + j);
        float v = 0.f;
#pragma unroll
        for (int p = 0; p < P; ++p) v += pv[p];
        lo[t][j] = silu_(v * 0.25f);
    }
    if (nr > NLO && blockIdx.x == 0 && threadIdx.x < NT * 4) {
        const int t = threadIdx.x / 4, j = NLO + threadIdx.x % 4;
        float v = 0.f;
        for (int p = 0; p < P; ++p) v += __ldcg(part + ((size_t)p * NT + t) * nr + j);
        inject_out[threadIdx.x] = v * 0.25f;
    }
    __syncthreads();
    TS(5);
    if (!hasC) return;
    if constexpr (UW == T_Q8L) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float xv[16];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 v = *(const float4*)(&lo[t][16 * (lane & 15) + 4 * k]);
                xv[4 * k] = v.x;
                xv[4 * k + 1] = v.y;
                xv[4 * k + 2] = v.z;
                xv[4 * k + 3] = v.w;
            }
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                float g0 = q8l_dot(wc8[cc][0], xv), g1 = q8l_dot(wc8[cc][1], xv);
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    g0 += __shfl_xor_sync(0xffffffffu, g0, o);
                    g1 += __shfl_xor_sync(0xffffffffu, g1, o);
                }
                const float o0 = __shfl_xor_sync(0xffffffffu, g0, 16), o1 = __shfl_xor_sync(0xffffffffu, g1, 16);
                float xs4[4];
#pragma unroll
                for (int sq = 0; sq < 4; ++sq) xs4[sq] = __shfl_sync(0xffffffffu, xq[t / 4], (8 * t + 2 * sq + cc) % 32);
                const int i = i0 + cc;
                if (lane == 0) {
                    const float gs[4] = {g0, o0, g1, o1};
                    float acc = xs4[0] * sigm_(gs[0]);
                    for (int sq = 1; sq < 4; ++sq) acc += xs4[sq] * sigm_(gs[sq]);
                    mixed[(size_t)t * E + i] = acc * 0.25f;
                }
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float x8[8];
            {
                const float4 a = *(const float4*)(&lo[t][8 * lane]);
                const float4 b = *(const float4*)(&lo[t][8 * lane + 4]);
                x8[0] = a.x; x8[1] = a.y; x8[2] = a.z; x8[3] = a.w;
                x8[4] = b.x; x8[5] = b.y; x8[6] = b.z; x8[7] = b.w;
            }
#pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                float g[4];
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    g[s] = q6k_dot(wc6[s][cc], x8);
                    g[s] = wsum_(g[s]);
                }
                const int i = i0 + cc;
                if (lane == 0) {
                    const size_t o = (size_t)t * 4 * E + i;
                    float acc = __ldcg(xn + o) * sigm_(g[0]);
                    for (int s = 1; s < 4; ++s) acc += __ldcg(xn + o + (size_t)s * E) * sigm_(g[s]);
                    mixed[(size_t)t * E + i] = acc * 0.25f;
                }
            }
        }
    }
}

}  // namespace hct

// host launcher: grid = SM count (56 on the P100), one block per SM. bar: a zeroed 8-byte device counter.
template <int UW>
inline void hc_tail_launch(const uint8_t* Wdi, size_t rbdi, const uint8_t* Wup, size_t rbup, float* res,
                           const float* out, const float* inject_in, const float* nw, float* xn, float* part,
                           float* mixed, float* inject_out, int mode, int nr, float eps, unsigned long long* bar, int T,
                           int nsm, cudaStream_t st) {
#define HCT(n)                                                                                                         \
    case n:                                                                                                            \
        hct::k_hc_tail<n, UW><<<nsm, hct::NTHR, 0, st>>>(Wdi, rbdi, Wup, rbup, res, out, inject_in, nw, xn, part, mixed, \
                                                          inject_out, mode, nr, eps, bar);                              \
        break;
    switch (T) {
        HCT(1) HCT(2) HCT(3) HCT(4) HCT(5) HCT(6) HCT(7) HCT(8)
    }
#undef HCT
}

}  // namespace solo
