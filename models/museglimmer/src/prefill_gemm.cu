// Project Muse: half2 Q4_K prefill GEMM.
// Algorithm inspired by the half2 prompt GEMM design of Project Neo (MIT):
// weights are represented as d*q - m with integer q, activations are scaled by a power of two,
// products accumulate in half2 and are flushed to fp32 at each weight scale block.
#include "prefill_gemm.h"
#include "muse_q4k.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace muse {

namespace {

constexpr int GH_XEXP = 3; // scaled activation max in [4, 8)

void check_cuda(cudaError_t err, const char * what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

// fp16 pair of two integer quants (0..15) without float conversions.
__device__ __forceinline__ uint32_t qpair_half(int a, int b) {
    const uint32_t u = 0x66006600u + (uint32_t) a + ((uint32_t) b << 16);
    const half2 c = __halves2half2(__ushort_as_half(0x6600), __ushort_as_half(0x6600));
    const half2 h = __hsub2(*(const half2 *) &u, c);
    return *(const uint32_t *) &h;
}

// One warp per (row, 256-value block). Writes Xh = fp16(x * 2^s), sinv = 2^-s and
// xs16 = fp32 sums of the 16-value slices of x * 2^s.
__global__ void __launch_bounds__(256) k_xprep(const float * __restrict__ X, int rows, int K,
                                               __half * __restrict__ Xh, float * __restrict__ sinv,
                                               float * __restrict__ xs16) {
    const int nb = K / 256;
    const long w = ((long) blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (w >= (long) rows * nb) return;
    const int r = (int) (w / nb);
    const int b = (int) (w % nb);
    const float * x = X + (size_t) r * K + b * 256 + lane * 8;
    const float4 a = *(const float4 *) x;
    const float4 c = *(const float4 *) (x + 4);
    float v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};

    float mx = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) mx = fmaxf(mx, fabsf(v[e]));
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    int ex = 0;
    if (mx > 0.f && mx <= 3.0e38f) frexpf(mx, &ex);
    const int s = max(min(GH_XEXP - ex, 60), -60);
    const float sc = ldexpf(1.f, s);

    float sum = 0.f;
    __align__(16) __half h[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float y = v[e] * sc;
        sum += y;
        h[e] = __float2half_rn(y);
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1); // even lane: sum of the 16-value slice
    *(uint4 *) (Xh + (size_t) r * K + b * 256 + lane * 8) = *(const uint4 *) h;
    if ((lane & 1) == 0) xs16[(size_t) r * (K / 16) + b * 16 + lane / 2] = sum;
    if (lane == 0) sinv[(size_t) r * nb + b] = ldexpf(1.f, -s);
}

// Dense token tile. 256 threads, BM output rows x BTT tokens per block.
// Each thread computes RM rows x RT tokens; a half2 accumulator holds two rows of one token.
template <int BM, int BTT, int RM, int RT>
__global__ void __launch_bounds__(256) k_gemm_q4k_h2(
        const uint8_t * __restrict__ W, int M, int K,
        const __half * __restrict__ Xh, const float * __restrict__ sinv, const float * __restrict__ xs16,
        float * __restrict__ Y, int N, int add) {
    static_assert((BM / RM) * (BTT / RT) == 256, "256 threads");
    static_assert(RM % 2 == 0 && RT % 2 == 0, "half2 tiling");
    static_assert(BM == 128, "weight prefetch expects 128 rows");
    static_assert(RT == 4, "X prefetch expects RT=4");
    constexpr int BK = 16;

    const int m0 = blockIdx.x * BM;
    const int n0 = blockIdx.y * BTT;
    const int tid = threadIdx.x;
    const size_t row_bytes = (size_t) (K / 256) * sizeof(block_q4_K);

    __shared__ __align__(16) __half Ws[2][BK][BM + 8];
    __shared__ __align__(16) __half Xs[2][BK][BTT + 8];
    __shared__ float Ds[2][BM], Ms[2][BM];
    __shared__ float Xsum[2][BTT], Ss[2][BTT];

    constexpr int NTX = BTT / RT;
    const int tx = tid % NTX;
    const int ty = tid / NTX;
    constexpr int NX = BTT * 2;

    float acc[RM][RT], t[RM][RT];
    half2 ah[RM / 2][RT];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RT; ++j) acc[i][j] = t[i][j] = 0.f;
#pragma unroll
    for (int i = 0; i < RM / 2; ++i)
#pragma unroll
        for (int j = 0; j < RT; ++j) ah[i][j] = __float2half2_rn(0.f);

    const int wrow = tid % BM;
    const int wgrp = tid / BM;
    int wq[8];
    float wd = 0.f, wm = 0.f;
    uint4 xv = make_uint4(0, 0, 0, 0);
    float xsv = 0.f, xiv = 0.f;

    auto fetch = [&](int k0) {
        const int m = m0 + wrow;
        if (m < M) {
            float qf[8];
            q4k_fetch8(W + (size_t) m * row_bytes, k0 + wgrp * 8, qf, wd, wm);
#pragma unroll
            for (int e = 0; e < 8; ++e) wq[e] = (int) qf[e];
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) wq[e] = 0;
            wd = wm = 0.f;
        }
        if (tid < NX) {
            const int tok = tid % BTT;
            const int p = tid / BTT;
            const int tn = n0 + tok;
            if (tn < N) {
                xv = *(const uint4 *) (Xh + (size_t) tn * K + k0 + p * 8);
                if (p == 0) {
                    xsv = xs16[(size_t) tn * (K / 16) + k0 / 16];
                    xiv = sinv[(size_t) tn * (K / 256) + k0 / 256];
                }
            } else {
                xv = make_uint4(0, 0, 0, 0);
                if (p == 0) xsv = xiv = 0.f;
            }
        }
    };

    auto commit = [&](int b) {
#pragma unroll
        for (int e = 0; e < 8; ++e) Ws[b][wgrp * 8 + e][wrow] = __int2half_rn(wq[e]);
        if (wgrp == 0) {
            Ds[b][wrow] = wd;
            Ms[b][wrow] = wm;
        }
        if (tid < NX) {
            const int tok = tid % BTT;
            const int p = tid / BTT;
            const __half * h = (const __half *) &xv;
#pragma unroll
            for (int e = 0; e < 8; ++e) Xs[b][p * 8 + e][tok] = h[e];
            if (p == 0) {
                Xsum[b][tok] = xsv;
                Ss[b][tok] = xiv;
            }
        }
    };

    fetch(0);
    commit(0);
    __syncthreads();

    int b = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) fetch(k0 + BK);

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            half2 w2[RM / 2], x2[RT / 2];
            if constexpr (RM == 8) {
                const uint4 u = *(const uint4 *) &Ws[b][k][ty * RM];
                w2[0] = *(const half2 *) &u.x;
                w2[1] = *(const half2 *) &u.y;
                w2[2] = *(const half2 *) &u.z;
                w2[3] = *(const half2 *) &u.w;
            } else {
                const uint2 u = *(const uint2 *) &Ws[b][k][ty * RM];
                w2[0] = *(const half2 *) &u.x;
                w2[1] = *(const half2 *) &u.y;
            }
            {
                const uint2 u = *(const uint2 *) &Xs[b][k][tx * RT];
                x2[0] = *(const half2 *) &u.x;
                x2[1] = *(const half2 *) &u.y;
            }
#pragma unroll
            for (int i = 0; i < RM / 2; ++i)
#pragma unroll
                for (int j = 0; j < RT; ++j)
                    ah[i][j] = __hfma2(w2[i], (j & 1) ? __high2half2(x2[j / 2]) : __low2half2(x2[j / 2]), ah[i][j]);
        }

        // Q4_K always carries the min term, applied per 16-value slice in fp32.
#pragma unroll
        for (int i = 0; i < RM; ++i) {
            const float mr = Ms[b][ty * RM + i];
#pragma unroll
            for (int j = 0; j < RT; ++j) t[i][j] = fmaf(-mr, Xsum[b][tx * RT + j], t[i][j]);
        }

        const bool flush32 = ((k0 + BK) % 32 == 0) || !more;
        if (flush32) {
#pragma unroll
            for (int i = 0; i < RM / 2; ++i) {
                const float d0 = Ds[b][ty * RM + 2 * i + 0];
                const float d1 = Ds[b][ty * RM + 2 * i + 1];
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                    const float2 f = __half22float2(ah[i][j]);
                    t[2 * i + 0][j] = fmaf(d0, f.x, t[2 * i + 0][j]);
                    t[2 * i + 1][j] = fmaf(d1, f.y, t[2 * i + 1][j]);
                    ah[i][j] = __float2half2_rn(0.f);
                }
            }
        }

        if (((k0 + BK) % 256 == 0) || !more) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
                const float si = Ss[b][tx * RT + j];
#pragma unroll
                for (int i = 0; i < RM; ++i) {
                    acc[i][j] = fmaf(si, t[i][j], acc[i][j]);
                    t[i][j] = 0.f;
                }
            }
        }

        if (more) commit(b ^ 1);
        __syncthreads();
        b ^= 1;
    }

#pragma unroll
    for (int j = 0; j < RT; ++j) {
        const int tn = n0 + tx * RT + j;
        if (tn >= N) continue;
#pragma unroll
        for (int i = 0; i < RM; ++i) {
            const int m = m0 + ty * RM + i;
            if (m >= M) continue;
            float * dst = Y + (size_t) tn * M + m;
            *dst = add ? (*dst + acc[i][j]) : acc[i][j];
        }
    }
}

// k-paired dense prefill GEMM: BM rows x BT tokens x 32 k per block.
// One half2 accumulator holds one output; its lanes sum the even and odd k products.
// The first WSTG threads stage weights (WPT values each), the next XSTG stage activations;
// all NTH threads participate in the compute tile.
template <int BM, int BT, int BK, int RM, int RT, int NTH, int MINB = 1, int WPT = 16>
__global__ void __launch_bounds__(NTH, MINB) k_gemm_q4k_h2kp(
        const uint8_t * __restrict__ W, int M, int K,
        const __half * __restrict__ Xh, const float * __restrict__ sinv, const float * __restrict__ xs16,
        float * __restrict__ Y, int N, int add) {
    constexpr int NTX = BT / RT;
    constexpr int NTY = BM / RM;
    constexpr int SP = BK + 8;
    constexpr int XU = BK / 8;
    constexpr int WSTG = BM * BK / WPT;
    constexpr int XSTG = BT * BK / 8;
    static_assert(NTX * NTY == NTH, "compute threads");
    static_assert((WPT == 8 || WPT == 16) && BK == 32, "supported weight staging");
    static_assert(WSTG == BM * (32 / WPT), "weight staging threads per row");
    static_assert(WSTG + XSTG <= NTH, "staging threads exceed block");
    static_assert((RM == 2 || RM == 4) && (RT == 2 || RT == 4) && BK == 32, "supported tile");

    constexpr int kMG = 4; // M-tile group reused from L2 across all N tiles
    const int n_tile = blockIdx.x / kMG;
    const int m_tile = blockIdx.y * kMG + (blockIdx.x % kMG);
    const int m_tiles = (M + BM - 1) / BM;
    if (m_tile >= m_tiles) return;
    const int m0 = m_tile * BM;
    const int n0 = n_tile * BT;
    const int tid = threadIdx.x;
    const size_t row_bytes = (size_t) (K / 256) * sizeof(block_q4_K);

    __shared__ __align__(16) __half Ws[2][BM][SP];
    __shared__ __align__(16) __half Xs[2][BT][SP];
    __shared__ float Ds[2][BM], Ms[2][BM];
    __shared__ float Xm[2][BT], Ss[2][BT];

    const int tx = tid % NTX;
    const int ty = tid / NTX;

    float acc[RM][RT];
    half2 ah[RM][RT];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RT; ++j) acc[i][j] = 0.f;

    const bool isw = tid < WSTG;
    const bool isa = tid >= WSTG && tid < WSTG + XSTG;
    const int wrow = isw ? (tid % BM) : 0;
    const int wh = isw ? (tid / BM) : 0;
    const int xt = isa ? tid - WSTG : 0;
    const int xtok = xt / XU;
    const int xp = xt % XU;

    uint4 wv0 = make_uint4(0, 0, 0, 0), wv1 = make_uint4(0, 0, 0, 0);
    float wd = 0.f, wm = 0.f;
    uint4 xv = make_uint4(0, 0, 0, 0);
    float xm = 0.f, si = 0.f;

    const int wrow_global = m0 + wrow;
    const bool wvalid = isw && wrow_global < M;
    const uint8_t * wbase = W + (size_t) (wvalid ? wrow_global : 0) * row_bytes;
    const int tn_global = n0 + xtok;
    const bool xvalid = isa && tn_global < N;
    const __half * xbase = Xh + (size_t) (xvalid ? tn_global : 0) * K;
    const float * xsum_base = xs16 + (size_t) (xvalid ? tn_global : 0) * (K / 16);
    const float * sinv_base = sinv + (size_t) (xvalid ? tn_global : 0) * (K / 256);

    auto fetch = [&](int k0) {
        if (isw) {
            if (wvalid) {
                const int sb = k0 >> 8;
                const int s = (k0 >> 5) & 7;
                const block_q4_K * blk = (const block_q4_K *) (wbase + (size_t) sb * sizeof(block_q4_K));
                if (wh == 0) {
                    float sc, mn;
                    q4k_scale_min(s, blk->scales, sc, mn);
                    wd = __low2float(blk->dm) * sc;
                    wm = __high2float(blk->dm) * mn;
                } else {
                    wd = wm = 0.f;
                }
                if constexpr (WPT == 8) {
                    const uint2 raw = *(const uint2 *) (blk->qs + 32 * (s >> 1) + wh * 8);
                    const uint32_t w[2] = {raw.x, raw.y};
                    int q[8];
#pragma unroll
                    for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
                        for (int bi = 0; bi < 4; ++bi) {
                            const uint32_t byte = (w[wi] >> (8 * bi)) & 0xffu;
                            q[wi * 4 + bi] = (s & 1) ? (int) (byte >> 4) : (int) (byte & 0xf);
                        }
                    }
                    wv0 = make_uint4(qpair_half(q[0], q[1]), qpair_half(q[2], q[3]),
                                     qpair_half(q[4], q[5]), qpair_half(q[6], q[7]));
                } else {
                    const uint4 raw = *(const uint4 *) (blk->qs + 32 * (s >> 1) + wh * 16);
                    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
                    int q[16];
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
#pragma unroll
                        for (int bi = 0; bi < 4; ++bi) {
                            const uint32_t byte = (w[wi] >> (8 * bi)) & 0xffu;
                            q[wi * 4 + bi] = (s & 1) ? (int) (byte >> 4) : (int) (byte & 0xf);
                        }
                    }
                    wv0 = make_uint4(qpair_half(q[0], q[1]), qpair_half(q[2], q[3]),
                                     qpair_half(q[4], q[5]), qpair_half(q[6], q[7]));
                    wv1 = make_uint4(qpair_half(q[8], q[9]), qpair_half(q[10], q[11]),
                                     qpair_half(q[12], q[13]), qpair_half(q[14], q[15]));
                }
            } else {
                wv0 = wv1 = make_uint4(0, 0, 0, 0);
                wd = wm = 0.f;
            }
        } else if (isa) {
            if (xvalid) {
                xv = *(const uint4 *) (xbase + k0 + xp * 8);
                if (xp == 0) {
                    xm = xsum_base[k0 / 16] + xsum_base[k0 / 16 + 1];
                    si = sinv_base[k0 >> 8];
                }
            } else {
                xv = make_uint4(0, 0, 0, 0);
                if (xp == 0) xm = si = 0.f;
            }
        }
    };

    auto commit = [&](int b) {
        if (isw) {
            if constexpr (WPT == 8) {
                *(uint4 *) &Ws[b][wrow][wh * 8] = wv0;
            } else {
                *(uint4 *) &Ws[b][wrow][wh * 16 + 0] = wv0;
                *(uint4 *) &Ws[b][wrow][wh * 16 + 8] = wv1;
            }
            if (wh == 0) {
                Ds[b][wrow] = wd;
                Ms[b][wrow] = wm;
            }
        } else if (isa) {
            *(uint4 *) &Xs[b][xtok][xp * 8] = xv;
            if (xp == 0) {
                Xm[b][xtok] = xm;
                Ss[b][xtok] = si;
            }
        }
    };

    fetch(0);
    commit(0);
    __syncthreads();

    int b = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) fetch(k0 + BK);

#pragma unroll
        for (int g = 0; g < BK / 8; ++g) {
            uint4 xq[RT];
#pragma unroll
            for (int j = 0; j < RT; ++j) {
                xq[j] = *(const uint4 *) &Xs[b][tx + NTX * j][g * 8];
            }
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const uint4 wq = *(const uint4 *) &Ws[b][ty + NTY * i][g * 8];
                const half2 w0 = *(const half2 *) &wq.x;
                const half2 w1 = *(const half2 *) &wq.y;
                const half2 w2 = *(const half2 *) &wq.z;
                const half2 w3 = *(const half2 *) &wq.w;
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                    const half2 x0 = *(const half2 *) &xq[j].x;
                    const half2 x1 = *(const half2 *) &xq[j].y;
                    const half2 x2 = *(const half2 *) &xq[j].z;
                    const half2 x3 = *(const half2 *) &xq[j].w;
                    if (g == 0) {
                        ah[i][j] = __hmul2(w0, x0);
                        ah[i][j] = __hfma2(w1, x1, ah[i][j]);
                        ah[i][j] = __hfma2(w2, x2, ah[i][j]);
                        ah[i][j] = __hfma2(w3, x3, ah[i][j]);
                    } else {
                        ah[i][j] = __hfma2(w0, x0, ah[i][j]);
                        ah[i][j] = __hfma2(w1, x1, ah[i][j]);
                        ah[i][j] = __hfma2(w2, x2, ah[i][j]);
                        ah[i][j] = __hfma2(w3, x3, ah[i][j]);
                    }
                }
            }
        }

#pragma unroll
        for (int i = 0; i < RM; ++i) {
            const float d = Ds[b][ty + NTY * i];
            const float m = Ms[b][ty + NTY * i];
#pragma unroll
            for (int j = 0; j < RT; ++j) {
                const float2 f = __half22float2(ah[i][j]);
                const float h = f.x + f.y;
                const float xmj = Xm[b][tx + NTX * j];
                const float sij = Ss[b][tx + NTX * j];
                const float v = fmaf(-m, xmj, d * h);
                acc[i][j] = fmaf(sij, v, acc[i][j]);
            }
        }

        if (more) commit(b ^ 1);
        __syncthreads();
        b ^= 1;
    }

#pragma unroll
    for (int i = 0; i < RM; ++i) {
        const int row = m0 + ty + NTY * i;
        if (row >= M) continue;
#pragma unroll
        for (int j = 0; j < RT; ++j) {
            const int tn = n0 + tx + NTX * j;
            if (tn >= N) continue;
            float * dst = Y + (size_t) tn * M + row;
            *dst = add ? (*dst + acc[i][j]) : acc[i][j];
        }
    }
}

constexpr int kBM = 128;
constexpr int kBTT = 64;
constexpr int kRM = 8;
constexpr int kRT = 4;

} // namespace

void prepare_activations(const float * X, int rows, int K, void * Xh, void * sinv, void * xs16) {
    if (rows <= 0) return;
    if (K <= 0 || K % 256 != 0) throw std::runtime_error("prepare_activations: K must be a multiple of 256");
    const long warps = (long) rows * (K / 256);
    const unsigned blocks = (unsigned) ((warps + 7) / 8);
    k_xprep<<<blocks, 256>>>((const float *) X, rows, K, (__half *) Xh, (float *) sinv, (float *) xs16);
    check_cuda(cudaGetLastError(), "k_xprep");
}

void gemm_q4k_h2_prepared(const uint8_t * W, int M, int K,
                          const void * Xh, const void * sinv, const void * xs16,
                          int N, float * Y, bool add) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0 || K % 256 != 0) throw std::runtime_error("gemm_q4k_h2: K must be a multiple of 256");
    static const bool use_kp = [] {
        const char * e = getenv("MUSE_GEMM_KP");
        return e == nullptr || atoi(e) != 0;
    }();
    if (use_kp) {
        const int variant = [] {
            const char * e = getenv("MUSE_GEMM_VARIANT");
            const int v = e ? atoi(e) : 1;
            return (v >= 2 && v <= 8) ? v : 1;
        }();
        constexpr int BK = 32, MG = 4;
        auto launch = [&](auto bmc, auto btc, auto rmc, auto rtc, auto nthc, auto minbc, auto wptc) {
            constexpr int BM = decltype(bmc)::value;
            constexpr int BT = decltype(btc)::value;
            constexpr int RM = decltype(rmc)::value;
            constexpr int RT = decltype(rtc)::value;
            constexpr int NTH = decltype(nthc)::value;
            constexpr int MINB = decltype(minbc)::value;
            constexpr int WPT = decltype(wptc)::value;
            const unsigned m_tiles = (unsigned) ((M + BM - 1) / BM);
            const unsigned n_tiles = (unsigned) ((N + BT - 1) / BT);
            const dim3 grid(n_tiles * MG, (m_tiles + MG - 1) / MG);
            k_gemm_q4k_h2kp<BM, BT, BK, RM, RT, NTH, MINB, WPT><<<grid, NTH>>>(
                W, M, K,
                (const __half *) Xh, (const float *) sinv, (const float *) xs16,
                Y, N, add ? 1 : 0);
        };
        static const int bt16_mode = [] {
            const char * e = getenv("MUSE_GEMM_BT16");
            return e ? atoi(e) : 13;
        }();
        if (bt16_mode && N <= 16) {
            if (bt16_mode == 2) {
                launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 16>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 128>{}, std::integral_constant<int, 1>{},
                       std::integral_constant<int, 16>{});
            } else if (bt16_mode == 3) {
                launch(std::integral_constant<int, 128>{}, std::integral_constant<int, 16>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 512>{}, std::integral_constant<int, 1>{},
                       std::integral_constant<int, 16>{});
            } else if (bt16_mode == 4) {
                launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 32>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{},
                       std::integral_constant<int, 256>{}, std::integral_constant<int, 1>{},
                       std::integral_constant<int, 16>{});
            } else if (bt16_mode == 5) {
                launch(std::integral_constant<int, 48>{}, std::integral_constant<int, 16>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 192>{}, std::integral_constant<int, 1>{},
                       std::integral_constant<int, 16>{});
            } else if (bt16_mode == 6) {
                launch(std::integral_constant<int, 96>{}, std::integral_constant<int, 16>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 384>{}, std::integral_constant<int, 1>{},
                       std::integral_constant<int, 16>{});
            } else if (bt16_mode == 7) {
                launch(std::integral_constant<int, 80>{}, std::integral_constant<int, 16>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 320>{}, std::integral_constant<int, 1>{},
                       std::integral_constant<int, 16>{});
            } else if (bt16_mode == 8) {
                launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 16>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 128>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 16>{});
            } else if (bt16_mode == 9) {
                launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 16>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 128>{}, std::integral_constant<int, 4>{},
                       std::integral_constant<int, 16>{});
            } else if (bt16_mode == 10) {
                launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 16>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 128>{}, std::integral_constant<int, 8>{},
                       std::integral_constant<int, 16>{});
            } else if (bt16_mode == 11) {
                launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 16>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 256>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 16>{});
            } else if (bt16_mode == 12) {
                launch(std::integral_constant<int, 48>{}, std::integral_constant<int, 16>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 192>{}, std::integral_constant<int, 3>{},
                       std::integral_constant<int, 16>{});
            } else if (bt16_mode == 13) {
                launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 16>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 128>{}, std::integral_constant<int, 6>{},
                       std::integral_constant<int, 16>{});
            } else if (bt16_mode == 14) {
                launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 16>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 128>{}, std::integral_constant<int, 5>{},
                       std::integral_constant<int, 16>{});
            } else if (bt16_mode == 15) {
                launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 16>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 128>{}, std::integral_constant<int, 3>{},
                       std::integral_constant<int, 16>{});
            } else if (bt16_mode == 16) {
                launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 16>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 128>{}, std::integral_constant<int, 7>{},
                       std::integral_constant<int, 16>{});
            } else {
                launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 16>{},
                       std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{},
                       std::integral_constant<int, 256>{}, std::integral_constant<int, 1>{},
                       std::integral_constant<int, 16>{});
            }
        } else if (variant == 2) {
            launch(std::integral_constant<int, 128>{}, std::integral_constant<int, 128>{},
                   std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{},
                   std::integral_constant<int, 1024>{}, std::integral_constant<int, 1>{},
                   std::integral_constant<int, 16>{});
        } else if (variant == 3) {
            launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 128>{},
                   std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{},
                   std::integral_constant<int, 1024>{}, std::integral_constant<int, 1>{},
                   std::integral_constant<int, 16>{});
        } else if (variant == 4) {
            launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
                   std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{},
                   std::integral_constant<int, 512>{}, std::integral_constant<int, 2>{},
                   std::integral_constant<int, 16>{});
        } else if (variant == 5) {
            launch(std::integral_constant<int, 128>{}, std::integral_constant<int, 64>{},
                   std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{},
                   std::integral_constant<int, 1024>{}, std::integral_constant<int, 1>{},
                   std::integral_constant<int, 16>{});
        } else if (variant == 6) {
            launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
                   std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{},
                   std::integral_constant<int, 512>{}, std::integral_constant<int, 2>{},
                   std::integral_constant<int, 16>{});
        } else if (variant == 7) {
            launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
                   std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{},
                   std::integral_constant<int, 512>{}, std::integral_constant<int, 2>{},
                   std::integral_constant<int, 8>{});
        } else if (variant == 8) {
            launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
                   std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{},
                   std::integral_constant<int, 512>{}, std::integral_constant<int, 2>{},
                   std::integral_constant<int, 8>{});
        } else {
            launch(std::integral_constant<int, 128>{}, std::integral_constant<int, 64>{},
                   std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{},
                   std::integral_constant<int, 512>{}, std::integral_constant<int, 1>{},
                   std::integral_constant<int, 16>{});
        }
        check_cuda(cudaGetLastError(), "k_gemm_q4k_h2kp");
        return;
    }
    const dim3 grid((unsigned) ((M + kBM - 1) / kBM), (unsigned) ((N + kBTT - 1) / kBTT));
    k_gemm_q4k_h2<kBM, kBTT, kRM, kRT><<<grid, 256>>>(
        W, M, K,
        (const __half *) Xh, (const float *) sinv, (const float *) xs16,
        Y, N, add ? 1 : 0);
    check_cuda(cudaGetLastError(), "k_gemm_q4k_h2");
}

namespace {

// Q4_K row block -> half, same arithmetic as the reference dequant: d*q - m per 32-value slice.
// One warp per Q4_K block: each lane reads two qwords and writes eight half values
// (128-bit store), eight blocks per 256-thread CTA.
__global__ void __launch_bounds__(256) k_dequant_q4k_half_v2(
        const block_q4_K * __restrict__ W, __half * __restrict__ Y, long long nb) {
    const int lane = threadIdx.x & 31;
    const long long ib = (long long) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (ib >= nb) return;
    const int il = lane >> 3;
    const int hi = (lane >> 2) & 1;
    const int ir = lane & 3;
    const uint4 hdr = *((const uint4 *) &W[ib]); // dm + scales[12], 16-byte aligned block
    const __half2 dm = *((const __half2 *) &hdr.x);
    const float dall = __low2float(dm);
    const float dmin = __high2float(dm);
    // All lanes of the warp reuse the same 12 scale bytes; select branchlessly because
    // j = 2*il + hi spans both packing cases within one warp.
    const uint32_t w0 = hdr.y;
    const uint32_t w1 = hdr.z;
    const uint32_t w2 = hdr.w;
    const int k = ((il & 1) << 1) | hi; // j & 3 where j = 2*il + hi
    const uint32_t b0 = (w0 >> (8 * k)) & 0xffu;
    const uint32_t b1 = (w1 >> (8 * k)) & 0xffu;
    const uint32_t b2 = (w2 >> (8 * k)) & 0xffu;
    const int h4 = il >> 1; // j >= 4
    const int sc = h4 ? (int) ((b2 & 0xF) | ((b0 >> 6) << 4)) : (int) (b0 & 63);
    const int mn = h4 ? (int) ((b2 >> 4) | ((b1 >> 6) << 4)) : (int) (b1 & 63);
    const float d = dall * (float) sc;
    const float m = dmin * (float) mn;
    const uint2 q = *((const uint2 *) (W[ib].qs + 32 * il + 8 * ir));
    uint32_t w[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint32_t qword = e < 2 ? q.x : q.y;
        const int b0 = (e & 1) * 2;
        const uint32_t byte0 = (qword >> (8 * b0)) & 0xffu;
        const uint32_t byte1 = (qword >> (8 * (b0 + 1))) & 0xffu;
        const int n0 = hi ? (int) (byte0 >> 4) : (int) (byte0 & 0xf);
        const int n1 = hi ? (int) (byte1 >> 4) : (int) (byte1 & 0xf);
        const __half h0 = __float2half_rn(d * (float) n0 - m);
        const __half h1 = __float2half_rn(d * (float) n1 - m);
        w[e] = (uint32_t) __half_as_ushort(h0) | ((uint32_t) __half_as_ushort(h1) << 16);
    }
    void * dst = Y + (size_t) ib * 256 + il * 64 + hi * 32 + 8 * ir;
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]) : "memory");
}

__global__ void __launch_bounds__(64) k_dequant_q4k_half(
        const block_q4_K * __restrict__ W, __half * __restrict__ Y, long long nb) {
    const long long ib = blockIdx.x;
    if (ib >= nb) return;
    const int t = threadIdx.x;
    const int il = t >> 4;
    const int ir = t & 7;
    const int hi = (t >> 3) & 1;
    const float dall = __low2float(W[ib].dm);
    const float dmin = __high2float(W[ib].dm);
    float sc, mn;
    q4k_scale_min(2 * il + hi, W[ib].scales, sc, mn);
    const float d = dall * sc;
    const float m = dmin * mn;
    const uint32_t qword = *((const uint32_t *) (W[ib].qs + 32 * il + 4 * ir));
    __align__(8) __half out[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t qb = (qword >> (8 * l)) & 0xffu;
        const int nib = hi ? (int) (qb >> 4) : (int) (qb & 0xf);
        out[l] = __float2half_rn(d * nib - m);
    }
    *((uint2 *) (Y + (size_t) ib * 256 + 4 * t)) = *((const uint2 *) out);
}

// One power-of-two scale per activation row, target max in [2^xexp, 2^(xexp+1)).
__global__ void __launch_bounds__(256) k_rms_norm_prescale_fold(
        const float * __restrict__ X, const float * __restrict__ W, int cols, float eps,
        __half * __restrict__ X16, float * __restrict__ cs, float * __restrict__ norm_out) {
    const int row = blockIdx.x;
    const float * x = X + (size_t) row * cols;
    float v[32];
    float ss = 0.f;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
        const int c = threadIdx.x + n * 256;
        float xv = 0.f;
        if (c < cols) xv = x[c];
        v[n] = xv;
        ss += xv * xv;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float red[32];
    __shared__ float scale;
    __shared__ float smax;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) scale = rsqrtf(t / (float) cols + eps);
    }
    __syncthreads();
    const float sc = scale;
    float m = 0.f;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
        const int c = threadIdx.x + n * 256;
        float y = 0.f;
        if (c < cols) {
            y = v[n] * sc;
            y *= W[c];
            v[n] = y;
            if (norm_out) norm_out[(size_t) row * cols + c] = y;
        }
        m = fmaxf(m, fabsf(y));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[wid] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (threadIdx.x == 0) smax = t;
    }
    __syncthreads();
    m = smax;
    int e = 0;
    if (m > 0.f && isfinite(m)) e = ilogbf(m) - GH_XEXP;
    if (e > 120) e = 120;
    if (e < -120) e = -120;
    const float s = ldexpf(1.f, -e);
    __half * y16 = X16 + (size_t) row * cols;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
        const int c = threadIdx.x + n * 256;
        if (c < cols) y16[c] = __float2half_rn(v[n] * s);
    }
    if (threadIdx.x == 0) cs[row] = ldexpf(1.f, e);
}

// Fused RMSNorm + residual add (cols <= 8192).
__global__ void __launch_bounds__(256) k_rms_norm_add_fold(
        const float * __restrict__ X, const float * __restrict__ R,
        const float * __restrict__ W, int cols, float eps,
        float * __restrict__ out, float * __restrict__ norm_out) {
    const int row = blockIdx.x;
    const float * x = X + (size_t) row * cols;
    const float * r = R + (size_t) row * cols;
    float v[32];
    float ss = 0.f;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
        const int c = threadIdx.x + n * 256;
        float xv = 0.f;
        if (c < cols) xv = x[c];
        v[n] = xv;
        ss += xv * xv;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float red[32];
    __shared__ float scale;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) scale = rsqrtf(t / (float) cols + eps);
    }
    __syncthreads();
    const float sc = scale;
    float * o = out + (size_t) row * cols;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
        const int c = threadIdx.x + n * 256;
        if (c < cols) {
            float y = v[n] * sc;
            y *= W[c];
            if (norm_out) norm_out[(size_t) row * cols + c] = y;
            o[c] = y + r[c];
        }
    }
}

// Fused sigmoid_gate + row prescale for the wo input (cols <= 4096).
__global__ void __launch_bounds__(256) k_sigmoid_gate_prescale_fold(
        const float * __restrict__ X, const float * __restrict__ G, int cols,
        __half * __restrict__ X16, float * __restrict__ cs, float * __restrict__ gated_out) {
    const int row = blockIdx.x;
    const float * x = X + (size_t) row * cols;
    const float * g = G + (size_t) row * cols;
    float v[16];
    float m = 0.f;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        const int c = threadIdx.x + n * 256;
        float y = 0.f;
        if (c < cols) {
            y = x[c] / (1.f + expf(-g[c]));
            if (gated_out) gated_out[(size_t) row * cols + c] = y;
        }
        v[n] = y;
        m = fmaxf(m, fabsf(y));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __shared__ float red[32];
    __shared__ float smax;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (threadIdx.x == 0) smax = t;
    }
    __syncthreads();
    m = smax;
    int e = 0;
    if (m > 0.f && isfinite(m)) e = ilogbf(m) - GH_XEXP;
    if (e > 120) e = 120;
    if (e < -120) e = -120;
    const float s = ldexpf(1.f, -e);
    __half * y16 = X16 + (size_t) row * cols;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        const int c = threadIdx.x + n * 256;
        if (c < cols) y16[c] = __float2half_rn(v[n] * s);
    }
    if (threadIdx.x == 0) cs[row] = ldexpf(1.f, e);
}

// Fused swiglu + row prescale for the FFN down input (block 512, cols <= 20480).
__global__ void __launch_bounds__(512) k_swiglu_prescale_fold(
        const float * __restrict__ GATE, const float * __restrict__ UP, int cols,
        __half * __restrict__ X16, float * __restrict__ cs, float * __restrict__ glu_out) {
    const int row = blockIdx.x;
    const float * g = GATE + (size_t) row * cols;
    const float * u = UP + (size_t) row * cols;
    float v[40];
    float m = 0.f;
#pragma unroll
    for (int n = 0; n < 40; ++n) {
        const int c = threadIdx.x + n * 512;
        float y = 0.f;
        if (c < cols) {
            const float x = g[c];
            y = (x / (1.f + expf(-x))) * u[c];
            if (glu_out) glu_out[(size_t) row * cols + c] = y;
        }
        v[n] = y;
        m = fmaxf(m, fabsf(y));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __shared__ float red[32];
    __shared__ float smax;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (threadIdx.x == 0) smax = t;
    }
    __syncthreads();
    m = smax;
    int e = 0;
    if (m > 0.f && isfinite(m)) e = ilogbf(m) - GH_XEXP;
    if (e > 120) e = 120;
    if (e < -120) e = -120;
    const float s = ldexpf(1.f, -e);
    __half * y16 = X16 + (size_t) row * cols;
#pragma unroll
    for (int n = 0; n < 40; ++n) {
        const int c = threadIdx.x + n * 512;
        if (c < cols) y16[c] = __float2half_rn(v[n] * s);
    }
    if (threadIdx.x == 0) cs[row] = ldexpf(1.f, e);
}

__global__ void __launch_bounds__(256) k_prescale_fold(
        const float * __restrict__ X, int K, __half * __restrict__ X16,
        float * __restrict__ cs, int xexp) {
    const int r = blockIdx.x;
    const float * x = X + (size_t) r * K;
    float m = 0.f;
    for (int k = threadIdx.x; k < K; k += 256) m = fmaxf(m, fabsf(x[k]));
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < 8 ? sm[threadIdx.x] : 0.f;
        for (int o = 4; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (threadIdx.x == 0) sm[0] = v;
    }
    __syncthreads();
    m = sm[0];
    int e = 0;
    if (m > 0.f && isfinite(m)) e = ilogbf(m) - xexp;
    if (e > 120) e = 120;
    if (e < -120) e = -120;
    const float s = ldexpf(1.f, -e);
    __half * y = X16 + (size_t) r * K;
    for (int k = threadIdx.x; k < K; k += 256) y[k] = __float2half_rn(x[k] * s);
    if (threadIdx.x == 0) cs[r] = ldexpf(1.f, e);
}

// Chained RMSNorm(post)+residual add and next RMSNorm+prescale (cols <= 8192).
__global__ void __launch_bounds__(256) k_rms_norm_add_prescale_fold(
        const float * __restrict__ X, const float * __restrict__ R,
        const float * __restrict__ W1, const float * __restrict__ W2,
        int cols, float eps1, float eps2, float * __restrict__ out, float * __restrict__ norm1_out,
        __half * __restrict__ X16, float * __restrict__ cs, float * __restrict__ norm2_out) {
    const int row = blockIdx.x;
    const float * x = X + (size_t) row * cols;
    const float * r = R + (size_t) row * cols;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ float red[32];
    __shared__ float scale;
    __shared__ float smax;
    float v[32];
    float ss = 0.f;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
        const int c = tid + n * 256;
        const float xv = c < cols ? x[c] : 0.f;
        v[n] = xv;
        ss += xv * xv;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __syncthreads();
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    if (tid < 32) {
        float t = tid < (blockDim.x >> 5) ? red[tid] : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (tid == 0) scale = rsqrtf(t / (float) cols + eps1);
    }
    __syncthreads();
    const float sc1 = scale;
    float ss2 = 0.f;
    float * o = out + (size_t) row * cols;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
        const int c = tid + n * 256;
        if (c < cols) {
            float y = v[n] * sc1;
            y *= W1[c];
            if (norm1_out) norm1_out[(size_t) row * cols + c] = y;
            y += r[c];
            v[n] = y;
            o[c] = y;
            ss2 += y * y;
        } else {
            v[n] = 0.f;
        }
    }
#pragma unroll
    for (int oi = 16; oi; oi >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, oi);
    __syncthreads();
    if (lane == 0) red[wid] = ss2;
    __syncthreads();
    if (tid < 32) {
        float t = tid < (blockDim.x >> 5) ? red[tid] : 0.f;
#pragma unroll
        for (int oi = 16; oi; oi >>= 1) t += __shfl_xor_sync(0xffffffffu, t, oi);
        if (tid == 0) scale = rsqrtf(t / (float) cols + eps2);
    }
    __syncthreads();
    const float sc2 = scale;
    float m = 0.f;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
        const int c = tid + n * 256;
        float y = 0.f;
        if (c < cols) {
            y = v[n] * sc2;
            y *= W2[c];
            if (norm2_out) norm2_out[(size_t) row * cols + c] = y;
            v[n] = y;
        }
        m = fmaxf(m, fabsf(y));
    }
#pragma unroll
    for (int oi = 16; oi; oi >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, oi));
    __syncthreads();
    if (lane == 0) red[wid] = m;
    __syncthreads();
    if (tid < 32) {
        float t = tid < (blockDim.x >> 5) ? red[tid] : 0.f;
#pragma unroll
        for (int oi = 16; oi; oi >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, oi));
        if (tid == 0) smax = t;
    }
    __syncthreads();
    m = smax;
    int e = 0;
    if (m > 0.f && isfinite(m)) e = ilogbf(m) - GH_XEXP;
    if (e > 120) e = 120;
    if (e < -120) e = -120;
    const float s = ldexpf(1.f, -e);
    __half * y16 = X16 + (size_t) row * cols;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
        const int c = tid + n * 256;
        if (c < cols) y16[c] = __float2half_rn(v[n] * s);
    }
    if (tid == 0) cs[row] = ldexpf(1.f, e);
}

// Vectorized SWiGLU + row prescale (cols divisible by 4, block 512).
__global__ void __launch_bounds__(512) k_swiglu_prescale_fold_vec(
        const float * __restrict__ GATE, const float * __restrict__ UP, int cols,
        __half * __restrict__ X16, float * __restrict__ cs, float * __restrict__ glu_out) {
    const int row = blockIdx.x;
    const float * g = GATE + (size_t) row * cols;
    const float * u = UP + (size_t) row * cols;
    const int tid = threadIdx.x;
    float4 v[10];
    float m = 0.f;
#pragma unroll
    for (int n = 0; n < 10; ++n) {
        const int c = 4 * (tid + n * 512);
        float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c < cols) {
            const float4 gg = *(const float4 *) (g + c);
            const float4 uu = *(const float4 *) (u + c);
            y.x = (gg.x / (1.f + expf(-gg.x))) * uu.x;
            y.y = (gg.y / (1.f + expf(-gg.y))) * uu.y;
            y.z = (gg.z / (1.f + expf(-gg.z))) * uu.z;
            y.w = (gg.w / (1.f + expf(-gg.w))) * uu.w;
        }
        v[n] = y;
        m = fmaxf(m, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __shared__ float red[32];
    __shared__ float smax;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) red[wid] = m;
    __syncthreads();
    if (tid < 32) {
        float t = tid < (blockDim.x >> 5) ? red[tid] : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (tid == 0) smax = t;
    }
    __syncthreads();
    m = smax;
    int e = 0;
    if (m > 0.f && isfinite(m)) e = ilogbf(m) - GH_XEXP;
    if (e > 120) e = 120;
    if (e < -120) e = -120;
    const float s = ldexpf(1.f, -e);
    __half * y16 = X16 + (size_t) row * cols;
#pragma unroll
    for (int n = 0; n < 10; ++n) {
        const int c = 4 * (tid + n * 512);
        if (c < cols) {
            const float4 y = v[n];
            const __half2 h01 = __floats2half2_rn(y.x * s, y.y * s);
            const __half2 h23 = __floats2half2_rn(y.z * s, y.w * s);
            uint2 packed;
            packed.x = *(const uint32_t *) &h01;
            packed.y = *(const uint32_t *) &h23;
            *(uint2 *) (y16 + c) = packed;
            if (glu_out) *(float4 *) (glu_out + (size_t) row * cols + c) = y;
        }
    }
    if (tid == 0) cs[row] = ldexpf(1.f, e);
}

// Vectorized sigmoid gate + row prescale (cols divisible by 4, block 256).
__global__ void __launch_bounds__(256) k_sigmoid_gate_prescale_fold_vec(
        const float * __restrict__ X, const float * __restrict__ G, int cols,
        __half * __restrict__ X16, float * __restrict__ cs, float * __restrict__ gated_out) {
    const int row = blockIdx.x;
    const float * x = X + (size_t) row * cols;
    const float * g = G + (size_t) row * cols;
    const int tid = threadIdx.x;
    float4 v[4];
    float m = 0.f;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int c = 4 * (tid + n * 256);
        float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
        if (c < cols) {
            const float4 xx = *(const float4 *) (x + c);
            const float4 gg = *(const float4 *) (g + c);
            y.x = xx.x / (1.f + expf(-gg.x));
            y.y = xx.y / (1.f + expf(-gg.y));
            y.z = xx.z / (1.f + expf(-gg.z));
            y.w = xx.w / (1.f + expf(-gg.w));
        }
        v[n] = y;
        m = fmaxf(m, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __shared__ float red[32];
    __shared__ float smax;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) red[wid] = m;
    __syncthreads();
    if (tid < 32) {
        float t = tid < (blockDim.x >> 5) ? red[tid] : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (tid == 0) smax = t;
    }
    __syncthreads();
    m = smax;
    int e = 0;
    if (m > 0.f && isfinite(m)) e = ilogbf(m) - GH_XEXP;
    if (e > 120) e = 120;
    if (e < -120) e = -120;
    const float s = ldexpf(1.f, -e);
    __half * y16 = X16 + (size_t) row * cols;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int c = 4 * (tid + n * 256);
        if (c < cols) {
            const float4 y = v[n];
            const __half2 h01 = __floats2half2_rn(y.x * s, y.y * s);
            const __half2 h23 = __floats2half2_rn(y.z * s, y.w * s);
            uint2 packed;
            packed.x = *(const uint32_t *) &h01;
            packed.y = *(const uint32_t *) &h23;
            *(uint2 *) (y16 + c) = packed;
            if (gated_out) *(float4 *) (gated_out + (size_t) row * cols + c) = y;
        }
    }
    if (tid == 0) cs[row] = ldexpf(1.f, e);
}

// FWHT H64 per 64-value segment, followed by sigmoid gate + row prescale (cols <= 4096).
__global__ void __launch_bounds__(256) k_fwht64_sigmoid_gate_prescale_fold(
        const float * __restrict__ X, const float * __restrict__ G, int cols,
        __half * __restrict__ X16, float * __restrict__ cs, float * __restrict__ gated_out) {
    const int row = blockIdx.x;
    const float * x = X + (size_t) row * cols;
    const float * g = G + (size_t) row * cols;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nseg = cols / 64;
    __shared__ float sh[8][64];
    __shared__ float red[32];
    __shared__ float smax;
    const float inv = rsqrtf(64.f);
    float vals[16];
    float m = 0.f;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int seg = wid + it * 8;
        float y0 = 0.f, y1 = 0.f;
        if (seg < nseg) {
            float * s = sh[wid];
            for (int j = lane; j < 64; j += 32) s[j] = x[seg * 64 + j];
            __syncwarp();
#pragma unroll
            for (int len = 1; len < 64; len <<= 1) {
                for (int t = lane; t < 32; t += 32) {
                    const int grp = t / len;
                    const int j = t % len;
                    const int idx = grp * 2 * len + j;
                    const float u = s[idx], vv = s[idx + len];
                    s[idx] = u + vv;
                    s[idx + len] = u - vv;
                }
                __syncwarp();
            }
            const int c0 = seg * 64 + lane;
            const int c1 = c0 + 32;
            y0 = (s[lane] * inv) / (1.f + expf(-g[c0]));
            y1 = (s[lane + 32] * inv) / (1.f + expf(-g[c1]));
        }
        vals[2 * it + 0] = y0;
        vals[2 * it + 1] = y1;
        m = fmaxf(m, fmaxf(fabsf(y0), fabsf(y1)));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[wid] = m;
    __syncthreads();
    if (tid < 32) {
        float t = tid < (blockDim.x >> 5) ? red[tid] : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (tid == 0) smax = t;
    }
    __syncthreads();
    m = smax;
    int e = 0;
    if (m > 0.f && isfinite(m)) e = ilogbf(m) - GH_XEXP;
    if (e > 120) e = 120;
    if (e < -120) e = -120;
    const float s = ldexpf(1.f, -e);
    __half * y16 = X16 + (size_t) row * cols;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int seg = wid + it * 8;
        if (seg < nseg) {
            const int c0 = seg * 64 + lane;
            const int c1 = c0 + 32;
            const float y0 = vals[2 * it + 0], y1 = vals[2 * it + 1];
            y16[c0] = __float2half_rn(y0 * s);
            y16[c1] = __float2half_rn(y1 * s);
            if (gated_out) {
                gated_out[(size_t) row * cols + c0] = y0;
                gated_out[(size_t) row * cols + c1] = y1;
            }
        }
    }
    if (tid == 0) cs[row] = ldexpf(1.f, e);
}

// Half weights/activations, 8xTN outputs per thread, half2 chains folded to fp32 every 256 K.
template <int BNN, bool FULL>
__global__ void __launch_bounds__(256, 1) k_gemm_fold(
        const __half * __restrict__ W, const __half * __restrict__ X,
        const float * __restrict__ cs, float * __restrict__ Y, float * __restrict__ Y1,
        int Mhalf, int M, int N, int K, int add) {
    static_assert(BNN == 32 || BNN == 64 || BNN == 128, "BNN");
    constexpr int BM = 128;
    constexpr int BK2 = 16;
    constexpr int TN = BNN / 16;
    constexpr int fold_k2 = 128;

    __shared__ __align__(16) uint32_t As[2][BK2][BM];
    __shared__ __align__(16) uint32_t Bs[2][BK2][BNN];

    const int t = threadIdx.x;
    const int tx = t >> 4;
    const int ty = t & 15;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BNN;

    float acc[8][TN];
    half2 h[8][TN];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = 0.f;
            h[i][j] = make_half2(0.f, 0.f);
        }
    }

    const int nload_b = BNN * 4;
    uint4 ra[2];
    uint4 rb[2];
    auto gload = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int l = t + 256 * i;
            const int r = l >> 2;
            const int c = l & 3;
            if constexpr (FULL) {
                ra[i] = *(const uint4 *) (W + (size_t) (m0 + r) * K + k0 + c * 8);
                if constexpr (BNN == 128) {
                    rb[i] = *(const uint4 *) (X + (size_t) (n0 + r) * K + k0 + c * 8);
                } else {
                    rb[i] = l < nload_b
                        ? *(const uint4 *) (X + (size_t) (n0 + r) * K + k0 + c * 8)
                        : make_uint4(0, 0, 0, 0);
                }
            } else {
                ra[i] = m0 + r < M
                    ? *(const uint4 *) (W + (size_t) (m0 + r) * K + k0 + c * 8)
                    : make_uint4(0, 0, 0, 0);
                rb[i] = (l < nload_b && n0 + r < N)
                    ? *(const uint4 *) (X + (size_t) (n0 + r) * K + k0 + c * 8)
                    : make_uint4(0, 0, 0, 0);
            }
        }
    };
    auto sstore = [&](int buf) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int l = t + 256 * i;
            const int r = l >> 2;
            const int c = l & 3;
            const int rs = r ^ (c << 3);
            As[buf][c * 4 + 0][rs] = ra[i].x;
            As[buf][c * 4 + 1][rs] = ra[i].y;
            As[buf][c * 4 + 2][rs] = ra[i].z;
            As[buf][c * 4 + 3][rs] = ra[i].w;
            if (l < nload_b) {
                Bs[buf][c * 4 + 0][rs] = rb[i].x;
                Bs[buf][c * 4 + 1][rs] = rb[i].y;
                Bs[buf][c * 4 + 2][rs] = rb[i].z;
                Bs[buf][c * 4 + 3][rs] = rb[i].w;
            }
        }
    };

    const int nt = K / (2 * BK2);
    gload(0);
    sstore(0);
    __syncthreads();

    for (int it = 0; it < nt; ++it) {
        const int buf = it & 1;
        if (it + 1 < nt) gload((it + 1) * 2 * BK2);
        const bool restart = ((it * BK2) % fold_k2) == 0;
#pragma unroll
        for (int k2 = 0; k2 < BK2; ++k2) {
            const int sw = (k2 >> 2) << 3;
            const uint4 a0 = *(const uint4 *) &As[buf][k2][(ty * 4) ^ sw];
            const uint4 a1 = *(const uint4 *) &As[buf][k2][(64 + ty * 4) ^ sw];
            const uint32_t a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            uint32_t b[TN];
            if constexpr (TN == 8) {
                const uint4 b0 = *(const uint4 *) &Bs[buf][k2][(tx * 4) ^ sw];
                const uint4 b1 = *(const uint4 *) &Bs[buf][k2][(64 + tx * 4) ^ sw];
                b[0] = b0.x; b[1] = b0.y; b[2] = b0.z; b[3] = b0.w;
                b[4] = b1.x; b[5] = b1.y; b[6] = b1.z; b[7] = b1.w;
            } else if constexpr (TN == 4) {
                const uint4 b0 = *(const uint4 *) &Bs[buf][k2][(tx * 4) ^ sw];
                b[0] = b0.x; b[1] = b0.y; b[2] = b0.z; b[3] = b0.w;
            } else {
                const uint2 b0 = *(const uint2 *) &Bs[buf][k2][(tx * 2) ^ sw];
                b[0] = b0.x; b[1] = b0.y;
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const half2 ai = *(const half2 *) &a[i];
                    const half2 bj = *(const half2 *) &b[j];
                    h[i][j] = (k2 == 0 && restart) ? __hmul2(bj, ai) : __hfma2(bj, ai, h[i][j]);
                }
            }
        }
        if ((((it + 1) * BK2) % fold_k2) == 0 || it + 1 == nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] += __half2float(__hadd(__low2half(h[i][j]), __high2half(h[i][j])));
                }
            }
        }
        if (it + 1 < nt) sstore(buf ^ 1);
        __syncthreads();
    }

    if constexpr (FULL) {
        const bool hi = Y1 && m0 >= Mhalf;
        float * const Yb = hi ? Y1 : Y;
        const int mb = hi ? (m0 - Mhalf) : m0;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = BNN == 128
                ? n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4)
                : n0 + tx * TN + j;
            const float s = cs[n];
#pragma unroll
            for (int ih = 0; ih < 2; ++ih) {
                const int m = mb + ih * 64 + ty * 4;
                float * dst = Yb + (size_t) n * Mhalf + m;
                float4 v = make_float4(acc[ih * 4 + 0][j] * s, acc[ih * 4 + 1][j] * s,
                                       acc[ih * 4 + 2][j] * s, acc[ih * 4 + 3][j] * s);
                if (add) {
                    const float4 old = *(const float4 *) dst;
                    v.x += old.x; v.y += old.y; v.z += old.z; v.w += old.w;
                }
                *(float4 *) dst = v;
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = BNN == 128
                ? n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4)
                : n0 + tx * TN + j;
            if (n >= N) continue;
            const float s = cs[n];
#pragma unroll
            for (int ih = 0; ih < 2; ++ih) {
                const int m = m0 + ih * 64 + ty * 4;
                if (m >= M) continue;
                float * dst = (Y1 && m >= Mhalf)
                    ? Y1 + (size_t) n * Mhalf + (m - Mhalf)
                    : Y + (size_t) n * Mhalf + m;
                float4 v = make_float4(acc[ih * 4 + 0][j] * s, acc[ih * 4 + 1][j] * s,
                                       acc[ih * 4 + 2][j] * s, acc[ih * 4 + 3][j] * s);
                if (add) {
                    const float4 old = *(const float4 *) dst;
                    v.x += old.x; v.y += old.y; v.z += old.z; v.w += old.w;
                }
                *(float4 *) dst = v;
            }
        }
    }
}

} // namespace

void prescale_activations_fold(const float * X, int rows, int K, void * X16, float * cs) {
    if (rows <= 0) return;
    if (K <= 0 || K % 32 != 0) throw std::runtime_error("prescale_activations_fold: bad K");
    k_prescale_fold<<<(unsigned) rows, 256>>>(X, K, (__half *) X16, cs, GH_XEXP);
    check_cuda(cudaGetLastError(), "k_prescale_fold");
}

void rms_norm_add_fold(const float * X, const float * R, const float * W, int rows, int cols,
                       float eps, float * out, float * norm_out) {
    if (rows <= 0) return;
    if (cols <= 0 || cols > 8192) throw std::runtime_error("rms_norm_add_fold: bad cols");
    k_rms_norm_add_fold<<<(unsigned) rows, 256>>>(X, R, W, cols, eps, out, norm_out);
    check_cuda(cudaGetLastError(), "k_rms_norm_add_fold");
}

void swiglu_prescale_fold(const float * gate, const float * up, int rows, int cols,
                          void * X16, float * cs, float * glu_out) {
    if (rows <= 0) return;
    if (cols <= 0 || cols > 20480) throw std::runtime_error("swiglu_prescale_fold: bad cols");
    if (cols % 4 == 0) {
        k_swiglu_prescale_fold_vec<<<(unsigned) rows, 512>>>(
            gate, up, cols, (__half *) X16, cs, glu_out);
        check_cuda(cudaGetLastError(), "k_swiglu_prescale_fold_vec");
    } else {
        k_swiglu_prescale_fold<<<(unsigned) rows, 512>>>(
            gate, up, cols, (__half *) X16, cs, glu_out);
        check_cuda(cudaGetLastError(), "k_swiglu_prescale_fold");
    }
}

void rms_norm_add_prescale_fold(const float * X, const float * R, const float * W1,
                                const float * W2, int rows, int cols, float eps1, float eps2,
                                float * out, float * norm1_out,
                                void * X16, float * cs, float * norm2_out) {
    if (rows <= 0) return;
    if (cols <= 0 || cols > 8192) throw std::runtime_error("rms_norm_add_prescale_fold: bad cols");
    k_rms_norm_add_prescale_fold<<<(unsigned) rows, 256>>>(
        X, R, W1, W2, cols, eps1, eps2, out, norm1_out, (__half *) X16, cs, norm2_out);
    check_cuda(cudaGetLastError(), "k_rms_norm_add_prescale_fold");
}

void rms_norm_prescale_fold(const float * X, const float * W, int rows, int cols, float eps,
                            void * X16, float * cs, float * norm_out) {
    if (rows <= 0) return;
    if (cols <= 0 || cols > 8192) throw std::runtime_error("rms_norm_prescale_fold: bad cols");
    k_rms_norm_prescale_fold<<<(unsigned) rows, 256>>>(
        X, W, cols, eps, (__half *) X16, cs, norm_out);
    check_cuda(cudaGetLastError(), "k_rms_norm_prescale_fold");
}

void sigmoid_gate_prescale_fold(const float * X, const float * gate, int rows, int cols,
                                void * X16, float * cs, float * gated_out) {
    if (rows <= 0) return;
    if (cols <= 0 || cols > 4096) throw std::runtime_error("sigmoid_gate_prescale_fold: bad cols");
    if (cols % 4 == 0) {
        k_sigmoid_gate_prescale_fold_vec<<<(unsigned) rows, 256>>>(
            X, gate, cols, (__half *) X16, cs, gated_out);
        check_cuda(cudaGetLastError(), "k_sigmoid_gate_prescale_fold_vec");
    } else {
        k_sigmoid_gate_prescale_fold<<<(unsigned) rows, 256>>>(
            X, gate, cols, (__half *) X16, cs, gated_out);
        check_cuda(cudaGetLastError(), "k_sigmoid_gate_prescale_fold");
    }
}

void fwht64_sigmoid_gate_prescale_fold(const float * X, const float * gate, int rows, int cols,
                                       void * X16, float * cs, float * gated_out) {
    if (rows <= 0) return;
    if (cols <= 0 || cols > 4096 || cols % 64 != 0) {
        throw std::runtime_error("fwht64_sigmoid_gate_prescale_fold: bad cols");
    }
    k_fwht64_sigmoid_gate_prescale_fold<<<(unsigned) rows, 256>>>(
        X, gate, cols, (__half *) X16, cs, gated_out);
    check_cuda(cudaGetLastError(), "k_fwht64_sigmoid_gate_prescale_fold");
}

// Single-token decode matvec: one warp per output row, x tiled in shared (2048 floats).
// Weight rows are read as Q4_K directly; no half staging buffer.
__device__ __forceinline__ void q4k_scale_min_hdr(
        int sub, const uint4 & hdr, float & dsc, float & dmn) {
    const int j = sub & 3;
    const uint32_t b0 = (hdr.y >> (8 * j)) & 0xFFu;
    const uint32_t b1 = (hdr.z >> (8 * j)) & 0xFFu;
    const uint32_t b2 = (hdr.w >> (8 * j)) & 0xFFu;
    const uint32_t sc = (sub < 4) ? (b0 & 63u) : ((b2 & 0xFu) | ((b0 >> 6) << 4));
    const uint32_t mn = (sub < 4) ? (b1 & 63u) : ((b2 >> 4) | ((b1 >> 6) << 4));
    const __half hd = __ushort_as_half((unsigned short) (hdr.x & 0xFFFFu));
    const __half hm = __ushort_as_half((unsigned short) (hdr.x >> 16));
    dsc = __half2float(hd) * (float) sc;
    dmn = __half2float(hm) * (float) mn;
}

__device__ __forceinline__ uint4 ld_cg_u4(const void * p) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint64_t ld_cg_u64(const void * p) {
    uint64_t r;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(r) : "l"(p));
    return r;
}

template <bool HDR_FAST, bool CG>
__global__ void __launch_bounds__(512) k_gemv_q4k(
        const uint8_t * __restrict__ W, int M, int K,
        const float * __restrict__ x, float * __restrict__ y) {
    constexpr int RPW = 4;
    constexpr int KTILE = 2048;
    constexpr int SUBPAD = 36;
    __shared__ float sx[(KTILE / 32) * SUBPAD];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = ((int) blockIdx.x * 16 + warp) * RPW;
    const int row_blocks = K / 256;
    const int sub = lane >> 2;
    const int part = lane & 3;
    float acc[RPW] = {0.f, 0.f, 0.f, 0.f};
    for (int kt = 0; kt < K; kt += KTILE) {
        for (int i = tid; i < KTILE; i += 512) {
            const int k = kt + i;
            sx[(i >> 5) * SUBPAD + (i & 31)] = (k < K) ? x[k] : 0.f;
        }
        __syncthreads();
        const int sb0 = kt / 256;
        const int sb1 = min(row_blocks, (kt + KTILE) / 256);
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int m = m0 + r;
            if (m >= M) continue;
            const uint8_t * row = W + (size_t) m * row_blocks * sizeof(block_q4_K);
            float a = acc[r];
            for (int sb = sb0; sb < sb1; ++sb) {
                const block_q4_K * b = (const block_q4_K *) (row + (size_t) sb * sizeof(block_q4_K));
                float d, mm;
                if (HDR_FAST) {
                    const uint4 hdr = CG ? ld_cg_u4(b) : *(const uint4 *) b;
                    q4k_scale_min_hdr(sub, hdr, d, mm);
                } else {
                    float sc, mn;
                    q4k_scale_min(sub, b->scales, sc, mn);
                    d = __low2float(b->dm) * sc;
                    mm = __high2float(b->dm) * mn;
                }
                const int g = sub >> 1;
                const int hi = sub & 1;
                const uint64_t qv = CG ? ld_cg_u64(b->qs + 32 * g + part * 8) : *(const uint64_t *) (b->qs + 32 * g + part * 8);
                const int sbase = ((sb - sb0) * 8 + sub) * SUBPAD + part * 8;
                const float4 x0 = *(const float4 *) (sx + sbase);
                const float4 x1 = *(const float4 *) (sx + sbase + 4);
                const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int nib = (int) ((qv >> (8 * e)) & 0xFFu);
                    const int q = hi ? (nib >> 4) : (nib & 0xF);
                    a = fmaf(d * (float) q - mm, xv[e], a);
                }
            }
            acc[r] = a;
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int m = m0 + r;
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (m < M && lane == 0) y[m] = a;
    }
}

template <bool HDR_FAST>
__global__ void __launch_bounds__(512) k_gemv_q4k_share(
        const uint8_t * __restrict__ W, int M, int K,
        const float * __restrict__ x, float * __restrict__ y) {
    constexpr int RPW = 4;
    constexpr int KTILE = 2048;
    constexpr int SUBPAD = 36;
    __shared__ float sx[(KTILE / 32) * SUBPAD];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = ((int) blockIdx.x * 16 + warp) * RPW;
    const int row_blocks = K / 256;
    const int sub = lane >> 2;
    const int part = lane & 3;
    const int g = sub >> 1;
    const int hi = sub & 1;
    float acc[RPW] = {0.f, 0.f, 0.f, 0.f};
    for (int kt = 0; kt < K; kt += KTILE) {
        for (int i = tid; i < KTILE; i += 512) {
            const int k = kt + i;
            sx[(i >> 5) * SUBPAD + (i & 31)] = (k < K) ? x[k] : 0.f;
        }
        __syncthreads();
        const int sb0 = kt / 256;
        const int sb1 = min(row_blocks, (kt + KTILE) / 256);
        for (int sb = sb0; sb < sb1; ++sb) {
            const int sbase = ((sb - sb0) * 8 + sub) * SUBPAD + part * 8;
            const float4 x0 = *(const float4 *) (sx + sbase);
            const float4 x1 = *(const float4 *) (sx + sbase + 4);
            const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int m = m0 + r;
                if (m >= M) continue;
                const block_q4_K * b = (const block_q4_K *) (W +
                    ((size_t) m * row_blocks + sb) * sizeof(block_q4_K));
                float d, mm;
                if (HDR_FAST) {
                    const uint4 hdr = *(const uint4 *) b;
                    q4k_scale_min_hdr(sub, hdr, d, mm);
                } else {
                    float sc, mn;
                    q4k_scale_min(sub, b->scales, sc, mn);
                    d = __low2float(b->dm) * sc;
                    mm = __high2float(b->dm) * mn;
                }
                const uint64_t qv = *(const uint64_t *) (b->qs + 32 * g + part * 8);
                float a = acc[r];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int nib = (int) ((qv >> (8 * e)) & 0xFFu);
                    const int q = hi ? (nib >> 4) : (nib & 0xF);
                    a = fmaf(d * (float) q - mm, xv[e], a);
                }
                acc[r] = a;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int m = m0 + r;
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (m < M && lane == 0) y[m] = a;
    }
}

template <bool HDR_FAST>
__global__ void __launch_bounds__(512) k_gemv_q4k_pair(
        const uint8_t * __restrict__ W, int M, int K,
        const float * __restrict__ x, float * __restrict__ y) {
    constexpr int RPW = 4;
    constexpr int KTILE = 2048;
    constexpr int SUBPAD = 36;
    __shared__ float sx[(KTILE / 32) * SUBPAD];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = ((int) blockIdx.x * 16 + warp) * RPW;
    const int row_blocks = K / 256;
    const int sbl = lane >> 4;
    const int r = lane & 15;
    const int g = r >> 2;
    const int part = r & 3;
    float acc[RPW] = {0.f, 0.f, 0.f, 0.f};
    for (int kt = 0; kt < K; kt += KTILE) {
        for (int i = tid; i < KTILE; i += 512) {
            const int k = kt + i;
            sx[(i >> 5) * SUBPAD + (i & 31)] = (k < K) ? x[k] : 0.f;
        }
        __syncthreads();
        const int sb0 = kt / 256;
        const int sb1 = min(row_blocks, (kt + KTILE) / 256);
#pragma unroll
        for (int rr = 0; rr < RPW; ++rr) {
            const int m = m0 + rr;
            if (m >= M) continue;
            const uint8_t * row = W + (size_t) m * row_blocks * sizeof(block_q4_K);
            float a = acc[rr];
            for (int sp = sb0; sp < sb1; sp += 2) {
                const int sb = sp + sbl;
                const block_q4_K * b = (const block_q4_K *) (row + (size_t) sb * sizeof(block_q4_K));
                float dl, ml, dh, mh;
                if (HDR_FAST) {
                    const uint4 hdr = *(const uint4 *) b;
                    q4k_scale_min_hdr(2 * g, hdr, dl, ml);
                    q4k_scale_min_hdr(2 * g + 1, hdr, dh, mh);
                } else {
                    float sl, nl, sh, nh;
                    q4k_scale_min(2 * g, b->scales, sl, nl);
                    q4k_scale_min(2 * g + 1, b->scales, sh, nh);
                    dl = __low2float(b->dm) * sl;
                    ml = __high2float(b->dm) * nl;
                    dh = __low2float(b->dm) * sh;
                    mh = __high2float(b->dm) * nh;
                }
                const uint64_t qv = *(const uint64_t *) (b->qs + r * 8);
                const int lb = sb - sb0;
                const int sbase_l = (lb * 8 + 2 * g) * SUBPAD + part * 8;
                const int sbase_h = (lb * 8 + 2 * g + 1) * SUBPAD + part * 8;
                const float4 xl0 = *(const float4 *) (sx + sbase_l);
                const float4 xl1 = *(const float4 *) (sx + sbase_l + 4);
                const float4 xh0 = *(const float4 *) (sx + sbase_h);
                const float4 xh1 = *(const float4 *) (sx + sbase_h + 4);
                const float xl[8] = {xl0.x, xl0.y, xl0.z, xl0.w, xl1.x, xl1.y, xl1.z, xl1.w};
                const float xh[8] = {xh0.x, xh0.y, xh0.z, xh0.w, xh1.x, xh1.y, xh1.z, xh1.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int byte = (int) ((qv >> (8 * e)) & 0xFFu);
                    a = fmaf(dl * (float) (byte & 0xF) - ml, xl[e], a);
                    a = fmaf(dh * (float) (byte >> 4) - mh, xh[e], a);
                }
            }
            acc[rr] = a;
        }
        __syncthreads();
    }
#pragma unroll
    for (int rr = 0; rr < RPW; ++rr) {
        const int m = m0 + rr;
        float a = acc[rr];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (m < M && lane == 0) y[m] = a;
    }
}

void gemv_q4k(const void * W, int M, int K, const float * x, float * y) {
    if (M <= 0 || K <= 0) return;
    if (K % 256 != 0) throw std::runtime_error("gemv_q4k: K must be a multiple of 256");
    const unsigned grid = (unsigned) ((M + 63) / 64);
    const char * e = getenv("MUSE_GEMV_V2");
    const int mode = e ? atoi(e) : 5;
    if (mode == 1) {
        k_gemv_q4k<true, false><<<grid, 512>>>((const uint8_t *) W, M, K, x, y);
    } else if (mode == 2) {
        k_gemv_q4k<true, true><<<grid, 512>>>((const uint8_t *) W, M, K, x, y);
    } else if (mode == 3) {
        k_gemv_q4k<false, true><<<grid, 512>>>((const uint8_t *) W, M, K, x, y);
    } else if (mode == 4) {
        k_gemv_q4k_share<true><<<grid, 512>>>((const uint8_t *) W, M, K, x, y);
    } else if (mode == 5) {
        k_gemv_q4k_pair<true><<<grid, 512>>>((const uint8_t *) W, M, K, x, y);
    } else if (mode == 6) {
        k_gemv_q4k_pair<false><<<grid, 512>>>((const uint8_t *) W, M, K, x, y);
    } else {
        k_gemv_q4k<false, false><<<grid, 512>>>((const uint8_t *) W, M, K, x, y);
    }
    check_cuda(cudaGetLastError(), "k_gemv_q4k");
}

void dequantize_q4k_half(const void * W, int M, int K, void * Whalf) {
    if (M <= 0 || K <= 0) return;
    if (K % 256 != 0) throw std::runtime_error("dequantize_q4k_half: K must be a multiple of 256");
    const long long nb = (long long) M * (K / 256);
    const char * e = getenv("MUSE_DEQUANT_V2");
    if (e && atoi(e) == 0) {
        k_dequant_q4k_half<<<(unsigned) nb, 64>>>((const block_q4_K *) W, (__half *) Whalf, nb);
        check_cuda(cudaGetLastError(), "k_dequant_q4k_half");
    } else {
        const long long blocks = (nb + 7) / 8;
        k_dequant_q4k_half_v2<<<(unsigned) blocks, 256>>>((const block_q4_K *) W, (__half *) Whalf, nb);
        check_cuda(cudaGetLastError(), "k_dequant_q4k_half_v2");
    }
}

int fold_choose_bn(int M, int N) {
    int bn = 128;
    if (const char * e = getenv("MUSE_FOLD_BN")) {
        const int v = atoi(e);
        if (v == 32 || v == 64 || v == 128) bn = v;
    } else {
        const int mt = (M + 127) / 128;
        const int cand[3] = {128, 64, 32};
        const double bcost[3] = {1.0, 0.58, 0.36};
        double best = 1e30;
        for (int k = 0; k < 3; ++k) {
            const int nt = (N + cand[k] - 1) / cand[k];
            const int waves = (mt * nt + 55) / 56;
            const double c = waves * bcost[k];
            if (c < best) {
                best = c;
                bn = cand[k];
            }
        }
    }
    return bn;
}

void gemm_fold_half_split(const void * Whalf, int M, int K, const void * X16, const float * cs,
                          int N, float * Y0, float * Y1, int Mhalf, bool add) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0 || K % 32 != 0) throw std::runtime_error("gemm_fold_half: K must be a multiple of 32");
    if (M % 4 != 0) throw std::runtime_error("gemm_fold_half: M must be a multiple of 4");
    if (Mhalf <= 0 || Mhalf > M || Mhalf % 4 != 0) {
        throw std::runtime_error("gemm_fold_half_split: bad Mhalf");
    }
    const int bn = fold_choose_bn(M, N);
    const unsigned m_tiles = (unsigned) ((M + 127) / 128);
    const unsigned n_tiles = (unsigned) ((N + bn - 1) / bn);
    const dim3 grid(n_tiles, m_tiles);
    const bool full = (M % 128 == 0) && (N % bn == 0) &&
                      (Y1 == nullptr || Mhalf % 128 == 0);
    if (bn == 128) {
        if (full) {
            k_gemm_fold<128, true><<<grid, 256>>>((const __half *) Whalf, (const __half *) X16, cs,
                                                  Y0, Y1, Mhalf, M, N, K, add ? 1 : 0);
        } else {
            k_gemm_fold<128, false><<<grid, 256>>>((const __half *) Whalf, (const __half *) X16, cs,
                                                   Y0, Y1, Mhalf, M, N, K, add ? 1 : 0);
        }
    } else if (bn == 64) {
        if (full) {
            k_gemm_fold<64, true><<<grid, 256>>>((const __half *) Whalf, (const __half *) X16, cs,
                                                 Y0, Y1, Mhalf, M, N, K, add ? 1 : 0);
        } else {
            k_gemm_fold<64, false><<<grid, 256>>>((const __half *) Whalf, (const __half *) X16, cs,
                                                  Y0, Y1, Mhalf, M, N, K, add ? 1 : 0);
        }
    } else {
        if (full) {
            k_gemm_fold<32, true><<<grid, 256>>>((const __half *) Whalf, (const __half *) X16, cs,
                                                 Y0, Y1, Mhalf, M, N, K, add ? 1 : 0);
        } else {
            k_gemm_fold<32, false><<<grid, 256>>>((const __half *) Whalf, (const __half *) X16, cs,
                                                  Y0, Y1, Mhalf, M, N, K, add ? 1 : 0);
        }
    }
    check_cuda(cudaGetLastError(), "k_gemm_fold");
}

void gemm_fold_half(const void * Whalf, int M, int K, const void * X16, const float * cs,
                    int N, float * Y, bool add) {
    gemm_fold_half_split(Whalf, M, K, X16, cs, N, Y, nullptr, M, add);
}

} // namespace muse