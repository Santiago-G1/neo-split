// Project Neo: tiled GEMM over quantized weights. A block computes 64 tokens x 64 output rows: each 64-wide K step
// dequantizes the 64x64 weight tile into shared memory (dq8, exact values) next to the 64x64 activation tile, then
// every thread accumulates a 4x4 sub-tile in fp32.
#include "gemm.h"
#include "mem.h"
#include "scratch.h"
#include "dequant.cuh"
#include "dot.cuh"
#include "util.h"
#include "gemmh.cuh"
#include "gemmn.h"

namespace solo {

namespace {

constexpr int BM = 64, BT = 64, BK = 64, PAD = 1;

template <int T>
__global__ void __launch_bounds__(256) k_gemm(const uint8_t* __restrict__ W, size_t rb, size_t eb, int K, int M,
                                               const float* __restrict__ X, int ldx, const int* __restrict__ xrow,
                                               float* __restrict__ Y, int ldy, const int* __restrict__ yrow,
                                               const GTile* __restrict__ tiles, const int* __restrict__ ntiles,
                                               int mode) {
    if ((int)blockIdx.y >= *ntiles) return;
    const GTile tl = tiles[blockIdx.y];
    const int m0 = blockIdx.x * BM;
    __shared__ float Ws[BM][BK + PAD];
    __shared__ float Xs[BT][BK + PAD];
    __shared__ int xr[BT];
    const int tid = threadIdx.x;
    if (tid < BT) {
        const int i = tl.start + tid;
        xr[tid] = tid < tl.cnt ? (xrow ? xrow[i] : i) : -1;
    }
    const uint8_t* We = W + (size_t)tl.e * eb;
    const int tx = tid % 16, ty = tid / 16;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += BK) {
        // weights: 64 rows x 8 groups of 8
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int gi = tid + 256 * r;
            const int row = gi / 8, grp = gi % 8;
            const int m = m0 + row;
            float v[8];
            if (m < M) {
                const int k = k0 + grp * 8;
                dq8<T>(We + (size_t)m * rb, k / 256, (k % 256) / 8, v);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = 0.f;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) Ws[row][grp * 8 + i] = v[i];
        }
        // activations: 64 tokens x 64 values
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int li = tid + 256 * r;  // 0..1023, 16 floats4 per token row
            const int tok = li / 16, q = li % 16;
            const int xrr = xr[tok];
            float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
            if (xrr >= 0) f = *(const float4*)(X + (size_t)xrr * ldx + k0 + q * 4);
            Xs[tok][q * 4 + 0] = f.x;
            Xs[tok][q * 4 + 1] = f.y;
            Xs[tok][q * 4 + 2] = f.z;
            Xs[tok][q * 4 + 3] = f.w;
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < BK; ++k) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = Xs[tx + 16 * i][k];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Ws[ty + 16 * j][k];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int tok = tx + 16 * i;
        if (tok >= tl.cnt) continue;
        const int yr = yrow ? yrow[tl.start + tok] : tl.start + tok;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int m = m0 + ty + 16 * j;
            if (m >= M) continue;
            float* d = Y + (size_t)yr * ldy + m;
            *d = mode ? *d + acc[i][j] : acc[i][j];
        }
    }
}

template <int T>
void launch(const DW& W, const float* X, int ldx, const int* xrow, float* Y, int ldy, const int* yrow,
            const GTile* tiles, const int* ntiles, int max_tiles, int mode, cudaStream_t st) {
    dim3 grid((unsigned)((W.M + BM - 1) / BM), (unsigned)max_tiles);
    k_gemm<T><<<grid, 256, 0, st>>>(W.d, W.row_bytes, W.expert_bytes(), (int)W.K, (int)W.M, X, ldx, xrow, Y, ldy, yrow,
                                    tiles, ntiles, mode);
}

// Register-blocked form: a block computes BM rows x BTT tokens with 256 threads, each RM rows x RT tokens. Weights
// are dequantized (exact, dq8) into shared memory transposed, Ws[k][row], so a thread reads its RM rows and RT
// tokens as vector loads: per k step, RM/4 + RT/4 (or /2) shared loads feed RM*RT FMAs.
template <int T, int BMm, int BTT, int BKK, int RM, int RT>
__global__ void __launch_bounds__(256) k_gemmT(const uint8_t* __restrict__ W, size_t rb, size_t eb, int K, int M,
                                                const float* __restrict__ X, int ldx, const int* __restrict__ xrow,
                                                float* __restrict__ Y, int ldy, const int* __restrict__ yrow,
                                                const GTile* __restrict__ tiles, const int* __restrict__ ntiles,
                                                int mode, float* __restrict__ part, size_t pstride) {
    static_assert((BMm / RM) * (BTT / RT) == 256, "256 threads");
    static_assert(RM % 4 == 0 && (RT == 2 || RT % 4 == 0), "vector loads");
    if ((int)blockIdx.y >= *ntiles) return;
    const GTile tl = tiles[blockIdx.y];
    const int m0 = blockIdx.x * BMm;
    constexpr int WP = BMm + 4, XP = BTT + 4;
    __shared__ __align__(16) float Ws[BKK][WP];
    __shared__ __align__(16) float Xs[BKK][XP];
    __shared__ int xr[BTT];
    __shared__ __align__(16) uint32_t tabs[qtab_words<T>() > 0 ? qtab_words<T>() : 1];
    const QTab tb = qtab_load<T>(tabs);
    const int tid = threadIdx.x;
    if (tid < BTT) {
        const int i = tl.start + tid;
        xr[tid] = tid < tl.cnt ? (xrow ? xrow[i] : i) : -1;
    }
    const uint8_t* We = W + (size_t)tl.e * eb;
    constexpr int NTX = BTT / RT;  // token groups
    const int tx = tid % NTX, ty = tid / NTX;
    float acc[RM][RT];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RT; ++j) acc[i][j] = 0.f;
    __syncthreads();
    // split K: part blockIdx.z of gridDim.z takes K range [kb, ke)
    const int kb = (int)((long)K / BKK * blockIdx.z / gridDim.z) * BKK, ke = (int)((long)K / BKK * (blockIdx.z + 1) / gridDim.z) * BKK;
    for (int k0 = kb; k0 < ke; k0 += BKK) {
        // weights: BMm rows x BKK/8 groups of 8 values
        constexpr int NG = BMm * (BKK / 8);
#pragma unroll
        for (int r = 0; r < NG / 256; ++r) {
            const int gi = tid + 256 * r;
            const int row = gi % BMm, grp = gi / BMm;
            const int m = m0 + row;
            float v[8];
            if (m < M) {
                const int k = k0 + grp * 8;
                dq8t<T>(We + (size_t)m * rb, k / 256, (k % 256) / 8, v, tb);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = 0.f;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) Ws[grp * 8 + i][row] = v[i];
        }
        // activations: BTT tokens x BKK values, stored [k][token]
        constexpr int NX = BTT * BKK / 4;
#pragma unroll
        for (int r = 0; r < (NX + 255) / 256; ++r) {
            const int li = tid + 256 * r;
            if (li < NX) {
                const int tok = li / (BKK / 4), q = li % (BKK / 4);
                const int xrr = xr[tok];
                float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
                if (xrr >= 0) f = *(const float4*)(X + (size_t)xrr * ldx + k0 + q * 4);
                Xs[q * 4 + 0][tok] = f.x;
                Xs[q * 4 + 1][tok] = f.y;
                Xs[q * 4 + 2][tok] = f.z;
                Xs[q * 4 + 3][tok] = f.w;
            }
        }
        __syncthreads();
#pragma unroll 4
        for (int k = 0; k < BKK; ++k) {
            float a[RT], b[RM];
            if constexpr (RT == 2) {
                const float2 t2 = *(const float2*)&Xs[k][tx * RT];
                a[0] = t2.x;
                a[1] = t2.y;
            } else {
#pragma unroll
                for (int j = 0; j < RT; j += 4) {
                    const float4 t4 = *(const float4*)&Xs[k][tx * RT + j];
                    a[j] = t4.x; a[j + 1] = t4.y; a[j + 2] = t4.z; a[j + 3] = t4.w;
                }
            }
#pragma unroll
            for (int i = 0; i < RM; i += 4) {
                const float4 w4 = *(const float4*)&Ws[k][ty * RM + i];
                b[i] = w4.x; b[i + 1] = w4.y; b[i + 2] = w4.z; b[i + 3] = w4.w;
            }
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RT; ++j) acc[i][j] = fmaf(a[j], b[i], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < RT; ++j) {
        const int tok = tx * RT + j;
        if (tok >= tl.cnt) continue;
        const int yr = yrow ? yrow[tl.start + tok] : tl.start + tok;
#pragma unroll
        for (int i = 0; i < RM; ++i) {
            const int m = m0 + ty * RM + i;
            if (m >= M) continue;
            float* d = (gridDim.z > 1 ? part + (size_t)blockIdx.z * pstride : Y) + (size_t)yr * ldy + m;
            *d = (mode && gridDim.z == 1) ? *d + acc[i][j] : acc[i][j];
        }
    }
}

// Pipelined form of k_gemmT (SOLO_GEMM_P, default on): k-slices of 16, two shared-memory buffers. While a block
// multiplies slice s from shared memory, each thread already holds slice s+1's dequantized weights and activations in
// registers (fetched before the multiply), and stores them into the other buffer afterwards: one barrier per slice.
// Activations are stored with the token index fastest across threads (no bank conflicts). The k order of every
// accumulation, and the split-K boundaries (multiples of 32), are those of k_gemmT, so results are identical.
template <int T, int BMm, int BTT, int RM, int RT>
__global__ void __launch_bounds__(256) k_gemmP(const uint8_t* __restrict__ W, size_t rb, size_t eb, int K, int M,
                                                const float* __restrict__ X, int ldx, const int* __restrict__ xrow,
                                                float* __restrict__ Y, int ldy, const int* __restrict__ yrow,
                                                const GTile* __restrict__ tiles, const int* __restrict__ ntiles,
                                                int mode, float* __restrict__ part, size_t pstride) {
    static_assert((BMm / RM) * (BTT / RT) == 256, "256 threads");
    static_assert(RM % 4 == 0 && (RT == 2 || RT % 4 == 0), "vector loads");
    constexpr int BK = 16;
    if ((int)blockIdx.y >= *ntiles) return;
    const GTile tl = tiles[blockIdx.y];
    const int m0 = blockIdx.x * BMm;
    constexpr int WP = BMm + 4, XP = BTT + 4;
    __shared__ __align__(16) float Ws[2][BK][WP];
    __shared__ __align__(16) float Xs[2][BK][XP];
    __shared__ int xr[BTT];
    __shared__ __align__(16) uint32_t tabs[qtab_words<T>() > 0 ? qtab_words<T>() : 1];
    const QTab tb = qtab_load<T>(tabs);
    const int tid = threadIdx.x;
    if (tid < BTT) {
        const int i = tl.start + tid;
        xr[tid] = tid < tl.cnt ? (xrow ? xrow[i] : i) : -1;
    }
    const uint8_t* We = W + (size_t)tl.e * eb;
    constexpr int NTX = BTT / RT;
    const int tx = tid % NTX, ty = tid / NTX;
    constexpr int NG = BMm * BK / 8, NGT = (NG + 255) / 256;   // weight groups of 8 per slice, per thread
    constexpr int NX = BTT * BK / 4, NXT = (NX + 255) / 256;   // activation float4s per slice, per thread
    float acc[RM][RT];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RT; ++j) acc[i][j] = 0.f;
    __syncthreads();
    float wv[NGT][8];
    float4 xv[NXT];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int r = 0; r < NGT; ++r) {
            const int gi = tid + 256 * r;
            const int row = gi % BMm, grp = gi / BMm;
            const int m = m0 + row;
            if (gi < NG && m < M) {
                const int k = k0 + grp * 8;
                dq8t<T>(We + (size_t)m * rb, k / 256, (k % 256) / 8, wv[r], tb);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) wv[r][i] = 0.f;
            }
        }
#pragma unroll
        for (int r = 0; r < NXT; ++r) {
            const int li = tid + 256 * r;
            xv[r] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (li < NX) {
                const int tok = li % BTT, q = li / BTT;
                const int xrr = xr[tok];
                if (xrr >= 0) xv[r] = *(const float4*)(X + (size_t)xrr * ldx + k0 + q * 4);
            }
        }
    };
    auto commit = [&](int b) {
#pragma unroll
        for (int r = 0; r < NGT; ++r) {
            const int gi = tid + 256 * r;
            if (gi < NG) {
                const int row = gi % BMm, grp = gi / BMm;
#pragma unroll
                for (int i = 0; i < 8; ++i) Ws[b][grp * 8 + i][row] = wv[r][i];
            }
        }
#pragma unroll
        for (int r = 0; r < NXT; ++r) {
            const int li = tid + 256 * r;
            if (li < NX) {
                const int tok = li % BTT, q = li / BTT;
                Xs[b][q * 4 + 0][tok] = xv[r].x;
                Xs[b][q * 4 + 1][tok] = xv[r].y;
                Xs[b][q * 4 + 2][tok] = xv[r].z;
                Xs[b][q * 4 + 3][tok] = xv[r].w;
            }
        }
    };
    // split K as k_gemmT (boundaries in multiples of 32)
    const int kb = (int)((long)K / 32 * blockIdx.z / gridDim.z) * 32, ke = (int)((long)K / 32 * (blockIdx.z + 1) / gridDim.z) * 32;
    fetch(kb);
    commit(0);
    __syncthreads();
    int b = 0;
    for (int k0 = kb; k0 < ke; k0 += BK) {
        const bool more = k0 + BK < ke;
        if (more) fetch(k0 + BK);
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[RT], w[RM];
            if constexpr (RT == 2) {
                const float2 t2 = *(const float2*)&Xs[b][k][tx * RT];
                a[0] = t2.x;
                a[1] = t2.y;
            } else {
#pragma unroll
                for (int j = 0; j < RT; j += 4) {
                    const float4 t4 = *(const float4*)&Xs[b][k][tx * RT + j];
                    a[j] = t4.x; a[j + 1] = t4.y; a[j + 2] = t4.z; a[j + 3] = t4.w;
                }
            }
#pragma unroll
            for (int i = 0; i < RM; i += 4) {
                const float4 w4 = *(const float4*)&Ws[b][k][ty * RM + i];
                w[i] = w4.x; w[i + 1] = w4.y; w[i + 2] = w4.z; w[i + 3] = w4.w;
            }
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RT; ++j) acc[i][j] = fmaf(a[j], w[i], acc[i][j]);
        }
        if (more) commit(b ^ 1);
        __syncthreads();
        b ^= 1;
    }
#pragma unroll
    for (int j = 0; j < RT; ++j) {
        const int tok = tx * RT + j;
        if (tok >= tl.cnt) continue;
        const int yr = yrow ? yrow[tl.start + tok] : tl.start + tok;
#pragma unroll
        for (int i = 0; i < RM; ++i) {
            const int m = m0 + ty * RM + i;
            if (m >= M) continue;
            float* d = (gridDim.z > 1 ? part + (size_t)blockIdx.z * pstride : Y) + (size_t)yr * ldy + m;
            *d = (mode && gridDim.z == 1) ? *d + acc[i][j] : acc[i][j];
        }
    }
}

// ---------------------------------------------------------------- half2 prompt GEMM (SOLO_GEMM_H2, default on; =0 fp32)
// See gemmh.cuh for what is fp16 and the bounds. Tiles, k order of the slices and split-K boundaries as k_gemmP.

// One warp per (row, 256-value block) of X: Xh = fp16(x 2^s) with max |x 2^s| in [8, 16), sinv = 2^-s,
// xs16 = fp32 sums of the 16-value slices of x 2^s (fixed order: 8 values per lane in order, then lane pairs).
__global__ void __launch_bounds__(256) k_xprep(const float* __restrict__ X, int ldx, int rows, int K,
                                               __half* __restrict__ Xh, float* __restrict__ sinv,
                                               float* __restrict__ xs16) {
    const int nb = K / 256;
    const long w = ((long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (w >= (long)rows * nb) return;
    const int r = (int)(w / nb), b = (int)(w % nb);
    const float* x = X + (size_t)r * ldx + b * 256 + lane * 8;
    const float4 a = *(const float4*)x, c = *(const float4*)(x + 4);
    float v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
    float mx = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) mx = fmaxf(mx, fabsf(v[e]));
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    int ex = 0;
    if (mx > 0.f && mx <= 3.0e38f) frexpf(mx, &ex);  // mx = f 2^ex, f in [0.5, 1)
    // mx 2^s in [2^(GH_XEXP-1), 2^GH_XEXP); tiny blocks stay tiny. |s| <= 60: k_gemmL forms ratios of two scales
    const int s = max(min(GH_XEXP - ex, 60), -60);
    const float sc = ldexpf(1.f, s);
    float sum = 0.f;
    __align__(16) __half h[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float y = v[e] * sc;  // power-of-two scaling, exact for normal results
        sum += y;
        h[e] = __float2half_rn(y);
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);  // even lane: values 16 (lane/2) .. +16
    *(uint4*)(Xh + (size_t)r * K + b * 256 + lane * 8) = *(const uint4*)h;
    if ((lane & 1) == 0) xs16[(size_t)r * (K / 16) + b * 16 + lane / 2] = sum;
    if (lane == 0) sinv[(size_t)r * nb + b] = ldexpf(1.f, -s);
}

// Each half2 accumulator holds two output rows of one token; 16 products (one per k of the slice) per flush.
template <int T, int BMm, int BTT, int RM, int RT>
__global__ void __launch_bounds__(256) k_gemmH(const uint8_t* __restrict__ W, size_t rb, size_t eb, int K, int M,
                                                const __half* __restrict__ Xh, const float* __restrict__ sinv,
                                                const float* __restrict__ xs16, const int* __restrict__ xrow,
                                                float* __restrict__ Y, int ldy, const int* __restrict__ yrow,
                                                const GTile* __restrict__ tiles, const int* __restrict__ ntiles,
                                                int mode, float* __restrict__ part, size_t pstride) {
    static_assert((BMm / RM) * (BTT / RT) == 256, "256 threads");
    static_assert(RM % 4 == 0 && RT % 2 == 0, "vector loads");
    static_assert(BMm * 2 == 256, "one weight group of 8 per thread per slice");
    constexpr bool MIN = gh_min<T>();
    constexpr int BK = 16;
    if ((int)blockIdx.y >= *ntiles) return;
    const GTile tl = tiles[blockIdx.y];
    const int m0 = blockIdx.x * BMm;
    constexpr int WP = BMm + 8, XP = BTT + 8;
    __shared__ __align__(16) __half Ws[2][BK][WP];
    __shared__ __align__(16) __half Xs[2][BK][XP];
    __shared__ float Ds[2][BMm], Ms[2][BMm], Ss[2][BTT], Xsum[2][BTT];
    __shared__ int xr[BTT];
    __shared__ __align__(16) uint32_t tabs[qtab_words<T>() > 0 ? qtab_words<T>() : 1];
    const QTab tb = qtab_load<T>(tabs);
    const int tid = threadIdx.x;
    if (tid < BTT) {
        const int i = tl.start + tid;
        xr[tid] = tid < tl.cnt ? (xrow ? xrow[i] : i) : -1;
    }
    const uint8_t* We = W + (size_t)tl.e * eb;
    constexpr int NTX = BTT / RT;
    const int tx = tid % NTX, ty = tid / NTX;
    constexpr int NX = BTT * 2;  // uint4 (8 halves) per slice
    float acc[RM][RT], t[RM][RT];
    half2 ah[RM / 2][RT];
    constexpr int FL = gh_flush<T>();
#pragma unroll
    for (int i = 0; i < RM / 2; ++i)
#pragma unroll
        for (int j = 0; j < RT; ++j) ah[i][j] = __float2half2_rn(0.f);
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RT; ++j) acc[i][j] = t[i][j] = 0.f;
    __syncthreads();
    const int wrow = tid % BMm, wgrp = tid / BMm;
    int wq[8];
    float wd = 0.f, wm = 0.f;
    uint4 xv = make_uint4(0, 0, 0, 0);
    float xsv = 0.f, xiv = 0.f;
    auto fetch = [&](int k0) {
        const int m = m0 + wrow;
        if (m < M) {
            const int k = k0 + wgrp * 8;
            dqi<T>(We + (size_t)m * rb, k / 256, (k % 256) / 8, wq, wd, wm, tb);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) wq[e] = 0;
            wd = wm = 0.f;
        }
        if (tid < NX) {
            const int tok = tid % BTT, p = tid / BTT;
            const int xrr = xr[tok];
            xv = xrr >= 0 ? *(const uint4*)(Xh + (size_t)xrr * K + k0 + p * 8) : make_uint4(0, 0, 0, 0);
            if (p == 0) {
                xsv = xrr >= 0 ? xs16[(size_t)xrr * (K / 16) + k0 / 16] : 0.f;
                xiv = xrr >= 0 ? sinv[(size_t)xrr * (K / 256) + k0 / 256] : 0.f;
            }
        }
    };
    auto commit = [&](int b) {
#pragma unroll
        for (int e = 0; e < 8; ++e) Ws[b][wgrp * 8 + e][wrow] = __int2half_rn(wq[e]);  // integers, exact
        if (wgrp == 0) {
            Ds[b][wrow] = wd;
            Ms[b][wrow] = wm;
        }
        if (tid < NX) {
            const int tok = tid % BTT, p = tid / BTT;
            const __half* h = (const __half*)&xv;
#pragma unroll
            for (int e = 0; e < 8; ++e) Xs[b][p * 8 + e][tok] = h[e];
            if (p == 0) {
                Xsum[b][tok] = xsv;
                Ss[b][tok] = xiv;
            }
        }
    };
    const int kb = (int)((long)K / 32 * blockIdx.z / gridDim.z) * 32, ke = (int)((long)K / 32 * (blockIdx.z + 1) / gridDim.z) * 32;
    fetch(kb);
    commit(0);
    __syncthreads();
    int b = 0;
    for (int k0 = kb; k0 < ke; k0 += BK) {
        const bool more = k0 + BK < ke;
        if (more) fetch(k0 + BK);
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            half2 w2[RM / 2], x2[RT / 2];
            if constexpr (RM == 4) {
                const uint2 u = *(const uint2*)&Ws[b][k][ty * RM];
                w2[0] = *(const half2*)&u.x;
                w2[1] = *(const half2*)&u.y;
            } else {
#pragma unroll
                for (int i = 0; i < RM / 8; ++i) {
                    const uint4 u = *(const uint4*)&Ws[b][k][ty * RM + 8 * i];
                    w2[4 * i + 0] = *(const half2*)&u.x;
                    w2[4 * i + 1] = *(const half2*)&u.y;
                    w2[4 * i + 2] = *(const half2*)&u.z;
                    w2[4 * i + 3] = *(const half2*)&u.w;
                }
            }
            if constexpr (RT == 2) {
                x2[0] = *(const half2*)&Xs[b][k][tx * RT];
            } else {
#pragma unroll
                for (int j = 0; j < RT / 4; ++j) {
                    const uint2 u = *(const uint2*)&Xs[b][k][tx * RT + 4 * j];
                    x2[2 * j + 0] = *(const half2*)&u.x;
                    x2[2 * j + 1] = *(const half2*)&u.y;
                }
            }
#pragma unroll
            for (int i = 0; i < RM / 2; ++i)
#pragma unroll
                for (int j = 0; j < RT; ++j)
                    ah[i][j] = __hfma2(w2[i], (j & 1) ? __high2half2(x2[j / 2]) : __low2half2(x2[j / 2]), ah[i][j]);
        }
        // flush the fp16 partials (FL = 16 or 32 terms) into fp32 at the end of the weights' scale block
        const bool flush = (k0 + BK) % FL == 0 || !more;
        if constexpr (MIN) {  // min term per 16-value slice (m is constant over the scale block)
            float xs[RT];
#pragma unroll
            for (int j = 0; j < RT; ++j) xs[j] = Xsum[b][tx * RT + j];
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float mr = Ms[b][ty * RM + i];
#pragma unroll
                for (int j = 0; j < RT; ++j) t[i][j] = fmaf(-mr, xs[j], t[i][j]);
            }
        }
        if (flush) {
            float dr[RM];
#pragma unroll
            for (int i = 0; i < RM; ++i) dr[i] = Ds[b][ty * RM + i];
#pragma unroll
            for (int i = 0; i < RM / 2; ++i)
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                    const float2 f = __half22float2(ah[i][j]);
                    t[2 * i][j] = fmaf(dr[2 * i], f.x, t[2 * i][j]);
                    t[2 * i + 1][j] = fmaf(dr[2 * i + 1], f.y, t[2 * i + 1][j]);
                    ah[i][j] = __float2half2_rn(0.f);
                }
        }
        if ((k0 + BK) % 256 == 0 || !more) {  // end of the activations' 256-value scale block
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
        const int tok = tx * RT + j;
        if (tok >= tl.cnt) continue;
        const int yr = yrow ? yrow[tl.start + tok] : tl.start + tok;
#pragma unroll
        for (int i = 0; i < RM; ++i) {
            const int m = m0 + ty * RM + i;
            if (m >= M) continue;
            float* d = (gridDim.z > 1 ? part + (size_t)blockIdx.z * pstride : Y) + (size_t)yr * ldy + m;
            *d = (mode && gridDim.z == 1) ? *d + acc[i][j] : acc[i][j];
        }
    }
}

// Check of the decomposition (SOLO_GEMM_H2 on): every value of every row: q integer, |q| <= 128, and d q - m equals
// dq8t's value (either rounding of d q - m, as nvcc may contract dq8's expression). Counts mismatches.
template <int T>
__global__ void k_gh_check(const uint8_t* __restrict__ W, size_t rb, long nrows, int K, unsigned* __restrict__ bad) {
    __shared__ __align__(16) uint32_t tabs[qtab_words<T>() > 0 ? qtab_words<T>() : 1];
    const QTab tb = qtab_load<T>(tabs);
    __syncthreads();
    const int ng = K / 8;
    for (long g = (long)blockIdx.x * blockDim.x + threadIdx.x; g < nrows * ng; g += (long)gridDim.x * blockDim.x) {
        const long r = g / ng;
        const int k = (int)(g % ng) * 8;
        float v[8], d, m;
        int q[8];
        dq8t<T>(W + (size_t)r * rb, k / 256, (k % 256) / 8, v, tb);
        dqi<T>(W + (size_t)r * rb, k / 256, (k % 256) / 8, q, d, m, tb);
        unsigned nb = 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const bool okq = q[e] >= -128 && q[e] <= 128;
            const float qf = (float)q[e];
            const float a = __fsub_rn(__fmul_rn(d, qf), m), c = fmaf(d, qf, -m);
            nb += !(okq && (a == v[e] || c == v[e]));
        }
        if (nb) atomicAdd(bad, nb);
    }
}

// half2 test path: scratch for the prepared activations, sized at gemm_init (max_T tokens). In the model's Scratch (scratch.h).
#define g_xh (scratch().xh)
#define g_xsinv (scratch().xsinv)
#define g_xs16 (scratch().xs16)
#define g_xh_cap (scratch().xh_cap)
int g_h2 = -1;
int g_gn = env_int("SOLO_GEMM_N", 1);  // k-paired half2 GEMM (gemmn.cuh); 0 = k_gemmH

template <int T>
void launchH(const DW& W, const int* xrow, float* Y, int ldy, const int* yrow, const GTile* tiles, const int* ntiles,
             int max_tiles, int mode, int bt, cudaStream_t st, int ks, float* part, size_t pstride) {
    Scratch& S = scratch();  // one thread-local lookup per call, not per use
    if constexpr (gh_type<T>()) {
        dim3 grid((unsigned)((W.M + 127) / 128), (unsigned)max_tiles, (unsigned)ks);
        if (g_gn) {
            launchN<T>(W, S.xh, S.xsinv, S.xs16, xrow, Y, ldy, yrow, tiles, ntiles, max_tiles, mode, bt, st, ks, part, pstride);
            return;
        }
        if (bt == 32)
            k_gemmH<T, 128, 32, 4, 4><<<grid, 256, 0, st>>>(W.d, W.row_bytes, W.expert_bytes(), (int)W.K, (int)W.M, S.xh,
                                                           S.xsinv, S.xs16, xrow, Y, ldy, yrow, tiles, ntiles, mode, part, pstride);
        else if (bt == 16)
            k_gemmH<T, 128, 16, 4, 2><<<grid, 256, 0, st>>>(W.d, W.row_bytes, W.expert_bytes(), (int)W.K, (int)W.M, S.xh,
                                                           S.xsinv, S.xs16, xrow, Y, ldy, yrow, tiles, ntiles, mode, part, pstride);
        else
            k_gemmH<T, 128, 64, 8, 4><<<grid, 256, 0, st>>>(W.d, W.row_bytes, W.expert_bytes(), (int)W.K, (int)W.M, S.xh,
                                                           S.xsinv, S.xs16, xrow, Y, ldy, yrow, tiles, ntiles, mode, part, pstride);
    }
}
template <int T> void gh_ok(bool& ok) { ok = gh_type<T>(); }
template <int T> void gh_check(const DW& W, unsigned* bad) {
    if constexpr (gh_type<T>()) {
        const long nrows = (long)W.M * W.E;
        k_gh_check<T><<<1024, 256>>>(W.d, W.row_bytes, nrows, (int)W.K, bad);
    }
}

#ifndef SOLO_MBK
#define SOLO_MBK 32
#endif
#ifndef SOLO_DBK
#define SOLO_DBK 32
#endif
// dense tiles: 128 rows x 64 tokens (8 x 4 per thread); expert tiles: 128 rows x 16 tokens (4 x 2 per thread)
template <int T>
void launchT(const DW& W, const float* X, int ldx, const int* xrow, float* Y, int ldy, const int* yrow,
             const GTile* tiles, const int* ntiles, int max_tiles, int mode, int bt, cudaStream_t st, int ks, float* part,
             size_t pstride) {
    dim3 grid((unsigned)((W.M + 127) / 128), (unsigned)max_tiles, (unsigned)ks);
    static const int gp = env_int("SOLO_GEMM_P", 1);
    if (gp) {
        if (bt == 32)
            k_gemmP<T, 128, 32, 4, 4><<<grid, 256, 0, st>>>(W.d, W.row_bytes, W.expert_bytes(), (int)W.K, (int)W.M, X, ldx,
                                                           xrow, Y, ldy, yrow, tiles, ntiles, mode, part, pstride);
        else if (bt == 16)
            k_gemmP<T, 128, 16, 4, 2><<<grid, 256, 0, st>>>(W.d, W.row_bytes, W.expert_bytes(), (int)W.K, (int)W.M, X, ldx,
                                                           xrow, Y, ldy, yrow, tiles, ntiles, mode, part, pstride);
        else
            k_gemmP<T, 128, 64, 8, 4><<<grid, 256, 0, st>>>(W.d, W.row_bytes, W.expert_bytes(), (int)W.K, (int)W.M, X, ldx,
                                                           xrow, Y, ldy, yrow, tiles, ntiles, mode, part, pstride);
        return;
    }
    if (bt == 32)
        k_gemmT<T, 128, 32, 32, 4, 4><<<grid, 256, 0, st>>>(W.d, W.row_bytes, W.expert_bytes(), (int)W.K, (int)W.M, X,
                                                          ldx, xrow, Y, ldy, yrow, tiles, ntiles, mode, part, pstride);
    else if (bt == 16)
        k_gemmT<T, 128, 16, SOLO_MBK, 4, 2><<<grid, 256, 0, st>>>(W.d, W.row_bytes, W.expert_bytes(), (int)W.K, (int)W.M, X,
                                                            ldx, xrow, Y, ldy, yrow, tiles, ntiles, mode, part, pstride);
    else
        k_gemmT<T, 128, 64, SOLO_DBK, 8, 4><<<grid, 256, 0, st>>>(W.d, W.row_bytes, W.expert_bytes(), (int)W.K, (int)W.M, X,
                                                            ldx, xrow, Y, ldy, yrow, tiles, ntiles, mode, part, pstride);
}

// one block of 256 threads (one per expert): pairs grouped by expert in (token, slot) order, deterministic
__global__ void __launch_bounds__(256) k_build_tiles(const int* __restrict__ ids, int npairs, int n_used, int n_expert,
                                                     int bt, int* __restrict__ pairs, int* __restrict__ toks,
                                                     GTile* __restrict__ tiles, int* __restrict__ ntiles) {
    extern __shared__ int sh[];  // ids [npairs]
    __shared__ int scan_c[256], scan_t[256];
    for (int p = threadIdx.x; p < npairs; p += blockDim.x) sh[p] = ids[p];
    __syncthreads();
    const int e = threadIdx.x;
    int c = 0;
    if (e < n_expert)
        for (int p = 0; p < npairs; ++p) c += sh[p] == e;
    const int nt = (c + bt - 1) / bt;
    scan_c[e] = c;
    scan_t[e] = nt;
    __syncthreads();
    // inclusive scans (256 entries, log steps)
    for (int o = 1; o < 256; o <<= 1) {
        const int a = e >= o ? scan_c[e - o] : 0, b = e >= o ? scan_t[e - o] : 0;
        __syncthreads();
        scan_c[e] += a;
        scan_t[e] += b;
        __syncthreads();
    }
    const int off = scan_c[e] - c, toff = scan_t[e] - nt;
    if (e < n_expert) {
        int q = off;
        for (int p = 0; p < npairs; ++p)
            if (sh[p] == e) {
                pairs[q] = p;
                toks[q] = p / n_used;
                ++q;
            }
        for (int s = 0, k = 0; s < c; s += bt, ++k) tiles[toff + k] = GTile{e, off + s, min(bt, c - s)};
    }
    if (e == 255) *ntiles = scan_t[255];
}

// Same output as k_build_tiles (pairs grouped by expert, in pair order within an expert), 1024 threads: warp w counts
// the experts of its pair range into its own row of a [32][256] table, the rows are turned into per-expert offsets,
// and each warp places its pairs in order (rank among the earlier lanes of the same expert by shuffles).
// mixA > 0 (split tile list): an expert's last tile goes to tiles [mixA, mixA + ntiles[1]) if it has at most cut tokens
// (for k_gemmS); all others are in tiles [0, ntiles[0])
__global__ void __launch_bounds__(1024) k_build_tiles2(const int* __restrict__ ids, int npairs, int n_used, int n_expert,
                                                       int bt, int* __restrict__ pairs, int* __restrict__ toks,
                                                       GTile* __restrict__ tiles, int* __restrict__ ntiles, int mixA = 0, int cut = 0) {
    __shared__ int cnt[32][256];
    __shared__ int scan_c[256], scan_t[256], scan_b[256];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    for (int i = tid; i < 32 * 256; i += 1024) (&cnt[0][0])[i] = 0;
    __syncthreads();
    const int S = (npairs + 31) / 32, p0 = w * S, p1 = min(npairs, p0 + S);
    for (int p = p0 + lane; p < p1; p += 32) atomicAdd(&cnt[w][ids[p]], 1);
    __syncthreads();
    int c = 0, nt = 0, nb = 0;
    if (tid < 256) {
        for (int v = 0; v < 32; ++v) {
            const int x = cnt[v][tid];
            cnt[v][tid] = c;  // exclusive prefix over the warps
            c += x;
        }
        if (tid >= n_expert) c = 0;
        nt = (c + bt - 1) / bt;
        if (mixA > 0) {
            const int r = c % bt;
            nb = r > 0 && r <= cut;
            nt -= nb;
        }
        scan_c[tid] = c;
        scan_t[tid] = nt;
        scan_b[tid] = nb;
    }
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        int a = 0, b = 0, d = 0;
        if (tid < 256 && tid >= o) a = scan_c[tid - o], b = scan_t[tid - o], d = scan_b[tid - o];
        __syncthreads();
        if (tid < 256) scan_c[tid] += a, scan_t[tid] += b, scan_b[tid] += d;
        __syncthreads();
    }
    if (tid < 256) {
        const int off = scan_c[tid] - c, toff = scan_t[tid] - nt;
        for (int v = 0; v < 32; ++v) cnt[v][tid] += off;
        for (int s = 0, k = 0; k < nt; s += bt, ++k) tiles[toff + k] = GTile{tid, off + s, min(bt, c - s)};
        if (nb) tiles[mixA + scan_b[tid] - 1] = GTile{tid, off + nt * bt, c - nt * bt};
        if (tid == 255) {
            ntiles[0] = scan_t[255];
            if (mixA > 0) ntiles[1] = scan_b[255];
        }
    }
    __syncthreads();
    for (int base = p0; base < p1; base += 32) {
        const int p = base + lane;
        const int e = p < p1 ? ids[p] : -1 - lane;  // distinct dummies for idle lanes
        int rank = 0;
        bool last = true;
        for (int j = 0; j < 32; ++j) {
            const int ej = __shfl_sync(0xffffffffu, e, j);
            rank += (j < lane && ej == e);
            last &= !(j > lane && ej == e);
        }
        if (p < p1) {
            const int pos = cnt[w][e] + rank;
            pairs[pos] = p;
            toks[pos] = p / n_used;
        }
        __syncwarp();
        if (p < p1 && last) cnt[w][e] += rank + 1;
        __syncwarp();
    }
}

__global__ void k_dense_tiles(GTile* tiles, int* ntiles, int T, int bt) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int n = (T + bt - 1) / bt;
    if (i < n) tiles[i] = GTile{0, i * bt, min(bt, T - i * bt)};
    if (i == 0) *ntiles = n;
}

__global__ void k_moe_combine(const float* __restrict__ yp, const float* __restrict__ w, float* __restrict__ moe,
                              int n_used, int n_embd) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float acc = 0.f;
    for (int k = 0; k < n_used; ++k) acc += yp[((size_t)t * n_used + k) * n_embd + i] * w[t * n_used + k];
    moe[(size_t)t * n_embd + i] = acc;
}

}  // namespace

#define SOLO_TYPE_SWITCH(t, F, ...)                                                              \
    switch (t) {                                                                                 \
        case T_F32: F<T_F32>(__VA_ARGS__); break;                                                \
        case T_F16: F<T_F16>(__VA_ARGS__); break;                                                \
        case T_BF16: F<T_BF16>(__VA_ARGS__); break;                                              \
        case T_Q4_0: F<T_Q4_0>(__VA_ARGS__); break;                                              \
        case T_Q8_0: F<T_Q8_0>(__VA_ARGS__); break;                                              \
        case T_Q4_K: F<T_Q4_K>(__VA_ARGS__); break;                                              \
        case T_Q5_K: F<T_Q5_K>(__VA_ARGS__); break;                                              \
        case T_Q6_K: F<T_Q6_K>(__VA_ARGS__); break;                                              \
        case T_IQ2_XXS: F<T_IQ2_XXS>(__VA_ARGS__); break;                                        \
        case T_IQ2_XS: F<T_IQ2_XS>(__VA_ARGS__); break;                                          \
        case T_IQ2_S: F<T_IQ2_S>(__VA_ARGS__); break;                                            \
        case T_IQ3_XXS: F<T_IQ3_XXS>(__VA_ARGS__); break;                                        \
        case T_IQ3_S: F<T_IQ3_S>(__VA_ARGS__); break;                                            \
        case T_IQ4_XS: F<T_IQ4_XS>(__VA_ARGS__); break;                                          \
        case T_IQ1_M: F<T_IQ1_M>(__VA_ARGS__); break;                                            \
        case T_Q4L:   F<T_Q4L>  (__VA_ARGS__); break;                                            \
        case T_Q5L:   F<T_Q5L>  (__VA_ARGS__); break;                                            \
        case T_Q6L:   F<T_Q6L>  (__VA_ARGS__); break;                                            \
        case T_I4L:   F<T_I4L>  (__VA_ARGS__); break;                                            \
        case T_Q8L: F<T_Q8L>(__VA_ARGS__); break;                                                \
        case T_I3L: F<T_I3L>(__VA_ARGS__); break;                                                \
        case T_I3L8: F<T_I3L8>(__VA_ARGS__); break;                                              \
        case T_2XXL: F<T_2XXL>(__VA_ARGS__); break;                                              \
        case T_2XSL: F<T_2XSL>(__VA_ARGS__); break;                                              \
        case T_2SL: F<T_2SL>(__VA_ARGS__); break;                                                \
        case T_3XXL: F<T_3XXL>(__VA_ARGS__); break;                                              \
        default: throw std::runtime_error(fmt("unsupported weight type %u", (unsigned)t));       \
    }

void gemm_tiles(const DW& W, const float* X, int ldx, const int* xrow, float* Y, int ldy, const int* yrow,
                const GTile* tiles, const int* ntiles_dev, int max_tiles, int mode, cudaStream_t st, int bt, int ks,
                float* part, size_t pstride, int xrows, bool prep, int h2_tokens) {
    Scratch& S = scratch();
    if (W.K % 64) throw std::runtime_error("gemm: K must be a multiple of 64");
    if (max_tiles <= 0) return;
    static const int v = env_int("SOLO_GEMM_V", 2);
    static const int h2_min = env_int("SOLO_GEMM_H2_MIN", 64);  // token count of the call from which half2 GEMM is used
    if (g_h2 < 0) g_h2 = env_int("SOLO_GEMM_H2", 1);
    const int h2t = h2_tokens < 0 ? xrows : h2_tokens;
    bool hok = false;
    if (g_h2 && v != 1 && xrows > 0 && h2t >= h2_min && W.K % 256 == 0 && S.xh && (size_t)xrows * W.K <= S.xh_cap) {
        SOLO_TYPE_SWITCH(W.type, gh_ok, hok);
    }
    if (hok) {
        const long warps = (long)xrows * (W.K / 256);
        if (prep) k_xprep<<<(unsigned)((warps + 7) / 8), 256, 0, st>>>(X, ldx, xrows, (int)W.K, S.xh, S.xsinv, S.xs16);
        if (bt == 8 && gemm_small_ok(W) && xrow && yrow && !mode && ks == 1) {
            gemm_small_launch(W, S.xh, S.xsinv, xrow, Y, ldy, yrow, tiles, ntiles_dev, max_tiles, st);
            CK(cudaGetLastError());
            return;
        }
        SOLO_TYPE_SWITCH(W.type, launchH, W, xrow, Y, ldy, yrow, tiles, ntiles_dev, max_tiles, mode, bt, st, ks, part, pstride);
    } else if (v == 1) {
        SOLO_TYPE_SWITCH(W.type, launch, W, X, ldx, xrow, Y, ldy, yrow, tiles, ntiles_dev, max_tiles, mode, st);
    } else {
        SOLO_TYPE_SWITCH(W.type, launchT, W, X, ldx, xrow, Y, ldy, yrow, tiles, ntiles_dev, max_tiles, mode, bt, st, ks, part, pstride);
    }
    CK(cudaGetLastError());
}

namespace {
__global__ void k_ksum(const float* __restrict__ part, size_t pstride, int ks, float* __restrict__ Y, int ldy, int M,
                       int mode) {
    const int t = blockIdx.y;
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    float s = 0.f;
    for (int p = 0; p < ks; ++p) s += part[p * pstride + (size_t)t * ldy + m];
    float* d = Y + (size_t)t * ldy + m;
    *d = mode ? *d + s : s;
}
constexpr size_t KPART_N = (size_t)8 << 20;
}  // namespace

// the split-K sums of the prompt GEMM, in the model's Scratch. The model may lend its own buffer (pend_x) instead, which
// it owns and frees itself, so the destructor must not free that one.
#define g_kpart (scratch().kpart_borrowed ? scratch().kpart_borrowed : scratch().kpart)

// most rows of X one half2 GEMM call can prepare (a multiple of 64)
int gemm_row_cap(const DW& W) {
    const size_t cap = scratch().xh_cap;
    return cap ? std::max<int>(64, (int)(cap / W.K) / 64 * 64) : 1 << 30;
}

void gemm(const DW& W, const float* X, float* Y, int T, int ldy, int mode, cudaStream_t st) {
    Scratch& S = scratch();
    // matrices of few rows get 16-token tiles, and K split in parts of 1024 (deterministic partial sums)
    static const int gn_sm = env_int("SOLO_GN_SM", 32);  // tile width of the matrices with few rows (shared expert)
    int bt = (W.M < 1024 && W.K < 4096) ? (g_gn && g_h2 ? gn_sm : 16) : 64;
    static const int gn_dbt = env_int("SOLO_GN_DBT", 32);  // k_gemmN dense tile width (test switch)
    static const int gn_d64 = env_int("SOLO_GN_D64", 1);  // 64-token tiles (512-thread k_gemmN) for K >= 2048
    if (bt == 64 && g_gn && g_h2) bt = (gn_d64 && W.K >= 2048 && W.M >= 1024) ? 64 : gn_dbt;
    // SOLO_GN_D128: 128-token tiles (k_gemmL with 8x8 register tiles) for the lane-sliced types once T fills two of them
    static const int gn_d128 = env_int("SOLO_GN_D128", 1) && env_int("SOLO_GN_L", 1);
    const bool ls = W.type == T_Q4L || W.type == T_Q5L || W.type == T_Q6L || W.type == T_I4L;
    if (bt == 64 && gn_d64 && gn_d128 && ls && g_gn && g_h2 && T >= 256) bt = 128;
    static const int gn_q128 = env_int("SOLO_GN_Q128", 1);  // the Q8L matrices (hc mixers, shared expert) too
    if (W.type == T_Q8L && gn_q128 && gn_d128 && g_gn && g_h2 && T >= 256) bt = 128;
    int ks = W.M < 1024 && W.K >= 2048 ? std::min<int>((int)(W.K / 1024), 8) : 1;
    if (bt == 128) {
        // one block per SM: a few long blocks leave SMs idle in the last round (M = 2048, T = 1024: 128 blocks on 56 SMs).
        // Split K in 2 or 3 parts when that shortens the rounds by more than a tenth.
        static const int ksd = env_int("SOLO_GN_KSD", 1);
        const int nb = ((T + 127) / 128) * (int)((W.M + 127) / 128);
        double best = (nb + 55) / 56;
        ks = 1;
        for (int k = 2; ksd && k <= std::min<int>(W.M < 1024 ? 8 : 3, (int)(W.K / 512)) && (size_t)k * T * ldy <= KPART_N; ++k) {
            const double c = (double)((nb * k + 55) / 56) / k;
            if (c < 0.9 * best) best = c, ks = k;
        }
    }
    const size_t pstride = (size_t)T * ldy;
    if (ks > 1) {
        if (!S.kpart) S.kpart = (float*)gpu_alloc(KPART_N * 4, "split-K sums");
        if ((size_t)ks * pstride > KPART_N) ks = std::max<int>(1, (int)(KPART_N / pstride));
    }
    const int n = (T + bt - 1) / bt;
    if (n > scratch().dense_cap) {
        if (scratch().dense_tiles) gpu_free(scratch().dense_tiles);
        if (scratch().dense_n) gpu_free(scratch().dense_n);
        scratch().dense_cap = std::max(n, 64);
        scratch().dense_tiles = (GTile*)gpu_alloc(scratch().dense_cap * sizeof(GTile), "dense tiles");
        scratch().dense_n = (int*)gpu_alloc(sizeof(int), "dense tiles");
    }
    k_dense_tiles<<<(n + 63) / 64, 64, 0, st>>>(scratch().dense_tiles, scratch().dense_n, T, bt);
    gemm_tiles(W, X, (int)W.K, nullptr, Y, ldy, nullptr, scratch().dense_tiles, scratch().dense_n, n, mode, st, bt, ks, S.kpart, pstride, T, true, T);
    if (ks > 1) k_ksum<<<dim3((unsigned)((W.M + 255) / 256), (unsigned)T), 256, 0, st>>>(S.kpart, pstride, ks, Y, ldy, (int)W.M, mode);
}

int moe_max_tiles(int T, int n_used, int n_expert, int bt) { return T * n_used / bt + n_expert; }

void moe_build_tiles(const int* ids, int T, int n_used, int n_expert, int bt, int* pairs, int* toks, GTile* tiles, int* ntiles,
                     cudaStream_t st) {
    if (n_expert != 256) throw std::runtime_error("moe tiles: 256 experts expected");
    static const int old_tiles = env_int("SOLO_TILES_OLD", 0);  // 1 = the single-warp-per-expert builder
    if (old_tiles || T * n_used > 32 * 1024)
        k_build_tiles<<<1, 256, T * n_used * sizeof(int), st>>>(ids, T * n_used, n_used, n_expert, bt, pairs, toks, tiles, ntiles);
    else
        k_build_tiles2<<<1, 1024, 0, st>>>(ids, T * n_used, n_used, n_expert, bt, pairs, toks, tiles, ntiles);
}

int moe_mix_off(int T, int n_used, int n_expert, int bt) { return T * n_used / bt + n_expert; }
void moe_build_tiles_mixed(const int* ids, int T, int n_used, int n_expert, int bt, int cut, int* pairs, int* toks, GTile* tiles,
                           int* ntiles, cudaStream_t st) {
    if (n_expert != 256 || T * n_used > 32 * 1024) throw std::runtime_error("moe mixed tiles: 256 experts, <= 32K pairs");
    k_build_tiles2<<<1, 1024, 0, st>>>(ids, T * n_used, n_used, n_expert, bt, pairs, toks, tiles, ntiles,
                                        moe_mix_off(T, n_used, n_expert, bt), cut);
}

void moe_combine(const float* yp, const float* w, float* moe, int T, int n_used, int n_embd, cudaStream_t st) {
    k_moe_combine<<<dim3((n_embd + 255) / 256, T), 256, 0, st>>>(yp, w, moe, n_used, n_embd);
}


}  // namespace solo

namespace solo {
// VRAM gemm_init(max_T, kpart) takes
size_t gemm_vram(int max_T) {
    const size_t cap = (size_t)max_T * 8192;
    size_t n = gpu_round(1024 * sizeof(GTile)) + gpu_round(4);
    if (env_int("SOLO_GEMM_H2", 1)) n += gpu_round(cap * 2) + gpu_round(cap / 256 * 4) + gpu_round(cap / 16 * 4);
    return n;
}
// allocate the GEMM's tile list and split-K scratch up front (nothing is allocated later, see mem.h)
size_t gemm_kpart_bytes() { return KPART_N * 4; }
void gemm_init(int max_T, void* kpart) {
    Scratch& s = scratch();
    if (kpart) s.kpart_borrowed = (float*)kpart;
    if (env_int("SOLO_GEMM_H2", 1) && !s.xh) {
        // largest X: max_T rows of K = 8192 (hc down_inject), or max_T * 8 rows of 512 (expert down)
        s.xh_cap = (size_t)max_T * 8192;
        s.xh = (__half*)gpu_alloc(s.xh_cap * sizeof(__half), "fp16 activations");
        s.xsinv = (float*)gpu_alloc(s.xh_cap / 256 * sizeof(float), "fp16 activations");
        s.xs16 = (float*)gpu_alloc(s.xh_cap / 16 * sizeof(float), "fp16 activations");
        fprintf(stderr, "solo: half2 prompt GEMM on (SOLO_GEMM_H2=0 for fp32): fp16 weights q and activations, %d-term partials (per-16 types stay at 16)\n",
                SOLO_GH_FLUSH);
    }
    if (!s.dense_tiles) {
        s.dense_cap = 1024;
        s.dense_tiles = (GTile*)gpu_alloc(s.dense_cap * sizeof(GTile), "dense tiles");
        s.dense_n = (int*)gpu_alloc(sizeof(int), "dense tiles");
    }
    if (!s.kpart && !s.kpart_borrowed) s.kpart = (float*)gpu_alloc(KPART_N * 4, "split-K sums");
}

// tests: 0 = fp32 GEMM, 1 = half2 GEMM (whichever SOLO_GEMM_N selects)
void gemm_set_h2(int on) { g_h2 = on; }
void gemm_set_n(int on) { g_gn = on; }
void gemm_set_dbg(int v) { gemmn_set_dbg(v); }

// SOLO_GEMM_H2 (default on): check the d q - m decomposition of every value of a matrix (load time)
void gemm_h2_check(const DW& W, const char* name) {
    if (!env_int("SOLO_GEMM_H2_CHECK", env_int("SOLO_GEMM_H2", 1)) || W.K % 256) return;
    bool ok = false;
    SOLO_TYPE_SWITCH(W.type, gh_ok, ok);
    if (!ok) return;
    unsigned* bad;
    bad = (unsigned*)gpu_tmp(4);
    CK(cudaMemset(bad, 0, 4));
    SOLO_TYPE_SWITCH(W.type, gh_check, W, bad);
    unsigned h = 0;
    CK(cudaMemcpy(&h, bad, 4, cudaMemcpyDeviceToHost));
    gpu_tmp_free(bad);
    if (h) throw std::runtime_error(fmt("gemm half2: %u values of %s do not decompose exactly", h, name));
}
}  // namespace solo
