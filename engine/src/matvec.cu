// Project Neo: matrix-vector products for every weight type (decode path).
// One warp per output row; lane j dequantizes values 8j..8j+7 of each 256-value super-block (dequant.cuh) and
// multiplies them with fp32 activations, accumulating in fp32. llama.cpp's P100 path quantizes the activations to
// q8_1 first; this keeps them in fp32, which is at least as precise.
#include "matvec.h"
#include "mem.h"
#include "scratch.h"
#include "dequant.cuh"
#include "dot.cuh"
#include "util.h"
#include "q8l.cuh"

#include <cstring>
#include <vector>

namespace solo {

namespace {

constexpr int WPB = 4;  // warps per block

// Split-K finish inside the matvec (SOLO_SK_FUSE, default off). After a warp's last unit, lane 0 (which stored all of
// the warp's partial sums) fences once; then the lanes take the warp's units and count arrivals per row group in
// parallel. The last of the P parts of a group to arrive sums its P partials in part order, exactly as k_reduce does
// (same operations, same order: bit-identical), and resets the counter for the next launch. cnt == nullptr keeps the
// partial sums for k_reduce or the caller. The warp's units: u0, u0 + us, ... < nunits; gof(u) = its row group.
template <class GF>
__device__ __forceinline__ void sk_tail(int* cnt, const float* part, int P, int nc, int nr, int R, float* y, int ldy,
                                        int r0, int mode, long u0, long us, long nunits, GF gof) {
    __syncwarp();
    if ((threadIdx.x & 31) == 0) __threadfence();
    __syncwarp();
    for (long u = u0 + (long)(threadIdx.x & 31) * us; u < nunits; u += 32 * us) {
        const int g = gof(u);
        if (atomicAdd(cnt + g, 1) == P - 1) {
            cnt[g] = 0;
            __threadfence();
            const int rb = g * R, nrow = min(R, nr - rb);
            for (int l = 0; l < nrow * nc; ++l) {
                const int i = l / nc, c = l % nc, r = rb + i;
                float sum = 0.f;
                for (int p = 0; p < P; ++p) sum += __ldcg(part + ((size_t)p * nc + c) * nr + r);
                float* dst = y + (size_t)c * ldy + r0 + r;
                *dst = mode ? *dst + sum : sum;
            }
        }
    }
}

template <int NC>
__device__ __forceinline__ void load_x8(const float* __restrict__ x, int K, int c, int off, float* xv) {
    const float4* p = (const float4*)(x + (size_t)c * K + off);
    float4 a = __ldg(p), b = __ldg(p + 1);
    xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w; xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
}

template <int T, int NC>
__global__ void __launch_bounds__(WPB * 32) k_matvec(const uint8_t* __restrict__ W, size_t rb, int K, int r0, int nr,
                                                     const float* __restrict__ x, float* __restrict__ y, int ldy,
                                                     int mode) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (r >= nr) return;
    const uint8_t* row = W + (size_t)(r0 + r) * rb;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.f;
    const int nsb = K / 256;
    for (int sb = 0; sb < nsb; ++sb) {
        float v[8];
        dq8<T>(row, sb, lane, v);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float xv[8];
            load_x8<NC>(x, K, c, sb * 256 + lane * 8, xv);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[c] = fmaf(v[i], xv[i], acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float s = acc[c];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        acc[c] = s;
    }
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float* dst = y + (size_t)c * ldy + r0 + r;
            *dst = mode ? *dst + acc[c] : acc[c];
        }
    }
}

// Pipelined staged form. A warp works through jobs: job = (group of R rows, K part, chunk of up to SMR bytes per
// row). It holds the next job's raw bytes in registers (coalesced 4-byte loads) while it decodes the current job
// from shared memory, so loads stay in flight during the arithmetic. Each activation load serves the R rows. Rows
// are 4-byte aligned (checked on the host). With P > 1 parts, part p writes partial sums to
// part + (p*ncol + c)*nr (summed in order by k_reduce).
constexpr int SWPB = 4, SMR = 1152;

template <int T, int R>
struct MvGeo {
    static constexpr int SBB = sb_bytes<T>();
    static constexpr int S = SMR / SBB > 0 ? SMR / SBB : 1;  // super-blocks per chunk
    // words per staged row: the chunk plus up to 15 bytes of alignment (16-byte loads), a multiple of 4 words
    static constexpr int ROWW = ((S * SBB + 3) / 4 + 4 + 3) & ~3;
    static constexpr int KP4 = (ROWW / 4 + 31) / 32;  // 16-byte register slots per lane per row
};

// HX = 1 (half2 test path): x is fp16 activations from k_x_to_h; xaux holds the per-(column, super-block) inverse
// scales [NC][nsb], then the fp32 sums of each 8 activations [NC][K/8] (for the Q4_K/Q5_K mins).
template <int T, int NC, int R, int HX = 0>
#ifndef SOLO_MV_MINB
#define SOLO_MV_MINB 1
#endif
__global__ void __launch_bounds__(SWPB * 32, SOLO_MV_MINB) k_matvec_p(const uint8_t* __restrict__ W, size_t rb, int K, int r0, int nr,
                                                        const float* __restrict__ x, float* __restrict__ y, int ldy,
                                                        int mode, float* __restrict__ part, int P,
                                                        const int* __restrict__ ids, int Me, int xdiv, int xsm,
                                                        const float* __restrict__ xaux = nullptr, int* cnt = nullptr) {
    using G = MvGeo<T, R>;
    constexpr int SBB = G::SBB, S = G::S, ROWW = G::ROWW, KP4 = G::KP4;
    __shared__ __align__(16) uint32_t sm[SWPB][R][ROWW];
    __shared__ __align__(16) uint32_t tabs[qtab_words<T>() > 0 ? qtab_words<T>() : 1];
    const QTab tb = qtab_load<T>(tabs);
    // activations in shared memory (xsm): one load per block instead of one L2 trip per super-block
    extern __shared__ __align__(16) float xs[];
    if (xsm)
        for (int i = threadIdx.x * 4; i < NC * K; i += blockDim.x * 4) *(float4*)(xs + i) = __ldg((const float4*)(x + i));
    __syncthreads();
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const int nsb = K / 256;
    const int ngroups = (nr + R - 1) / R;
    // chunks per part: parts split the super-blocks evenly; a part of nsb/P super-blocks has ceil(./S) chunks
    const int sbp_max = (nsb + P - 1) / P;
    const int cpp = (sbp_max + S - 1) / S;
    const long njobs = (long)ngroups * P * cpp;
    const long nwarps = (long)gridDim.x * SWPB;
    long job = (long)blockIdx.x * SWPB + wi;

    // job -> (group, part, chunk); jobs of one (group, part) are consecutive for a warp only if nwarps == 1, so
    // each warp takes runs of cpp jobs: job index counts (group, part) units, the chunk loop is inside
    uint4 buf[R][KP4];
    int mis[R];
    auto unit_geom = [&](long u, int& g, int& p, int& sb_lo, int& sb_hi) {
        g = (int)(u / P);
        p = (int)(u % P);
        sb_lo = p * nsb / P;
        sb_hi = (p + 1) * nsb / P;
    };
    auto fetch = [&](int g, int s0, int ns) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const int row = g * R + i;
            if (row >= nr) break;
            const size_t prow = ids ? (size_t)ids[row / Me] * Me + row % Me : (size_t)(r0 + row);
            const uintptr_t a = (uintptr_t)(W + prow * rb + (size_t)s0 * SBB);
            // 16-byte loads through L2 (ld.global.cg) from the 16-byte boundary at or before the chunk
            mis[i] = (int)(a & 15);
            const uint4* src = (const uint4*)(a - mis[i]);
            const int n4 = (ns * SBB + mis[i] + 15) / 16;
#pragma unroll
            for (int k = 0; k < KP4; ++k) {
                const int w = lane + 32 * k;
                if (w < n4) buf[i][k] = ldw128(src + w);
            }
        }
    };
    const long nunits = (long)ngroups * P;
    (void)njobs;
    long u = job;
    if (u >= nunits) return;
    int g, p, sb_lo, sb_hi;
    unit_geom(u, g, p, sb_lo, sb_hi);
    int s0 = sb_lo;
    fetch(g, s0, min(S, sb_hi - s0));
    float acc[R][NC];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[i][c] = 0.f;
    while (true) {
        // commit the fetched chunk to shared memory
        const int ns = min(S, sb_hi - s0);
        int cmis[R];
        __syncwarp();
#pragma unroll
        for (int i = 0; i < R; ++i) {
            cmis[i] = mis[i];
#pragma unroll
            for (int k = 0; k < KP4; ++k) {
                const int w = lane + 32 * k;
                if (4 * w < ROWW) *(uint4*)&sm[wi][i][4 * w] = buf[i][k];
            }
        }
        __syncwarp();
        // the next job: next chunk of this unit, or the first chunk of the next unit
        const int cur_g = g, cur_s0 = s0, cur_hi = sb_hi, cur_p = p;
        bool more = true;
        if (s0 + S < sb_hi) {
            s0 += S;
        } else {
            u += nwarps;
            if (u < nunits) {
                unit_geom(u, g, p, sb_lo, sb_hi);
                s0 = sb_lo;
            } else {
                more = false;
            }
        }
        if (more) fetch(g, s0, min(S, sb_hi - s0));
        // decode the committed chunk
        const int nrow = min(R, nr - cur_g * R);
        // expert mode: the rows of a group share one slot; its activations are column slot / xdiv
        const float* xg = ids ? x + (size_t)((cur_g * R) / Me / xdiv) * K : x;
        if constexpr (HX) {
            const half* xh_base = (const half*)x;
            for (int s = 0; s < ns; ++s) {
                const int sbi = cur_s0 + s, off = sbi * 256 + lane * 8;
                half2 xh[NC][4];
                float xi[NC], xsum[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const uint4 v = __ldg((const uint4*)(xh_base + (size_t)c * K + off));
                    xh[c][0] = u2h2(v.x);
                    xh[c][1] = u2h2(v.y);
                    xh[c][2] = u2h2(v.z);
                    xh[c][3] = u2h2(v.w);
                    xi[c] = __ldg(xaux + c * nsb + sbi);
                    xsum[c] = (T == T_Q4_K || T == T_Q5_K) ? __ldg(xaux + NC * nsb + (size_t)c * (K / 8) + off / 8) : 0.f;
                }
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    if (i >= nrow) break;
                    dotq_h<T, NC>((const uint8_t*)sm[wi][i] + cmis[i], s, lane, xh, xi, xsum, acc[i], tb);
                }
            }
        } else
        for (int s = 0; s < ns; ++s) {
            const int off = (cur_s0 + s) * 256 + lane * 8;
            float xv[NC][8];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (xsm) {
                    const float4* p = (const float4*)(xs + (size_t)c * K + off);
                    const float4 a = p[0], b = p[1];
                    xv[c][0] = a.x; xv[c][1] = a.y; xv[c][2] = a.z; xv[c][3] = a.w;
                    xv[c][4] = b.x; xv[c][5] = b.y; xv[c][6] = b.z; xv[c][7] = b.w;
                } else {
                    load_x8<NC>(xg, K, c, off, xv[c]);
                }
            }
#pragma unroll
            for (int i = 0; i < R; ++i) {
                if (i >= nrow) break;
#ifdef SOLO_MV_NODOT
                acc[i][0] += __uint_as_float(sm[wi][i][(s * SBB / 4 + lane) % ROWW]) * xv[0][0];
#else
                dotq<T, NC>((const uint8_t*)sm[wi][i] + cmis[i], s, lane, xv, acc[i], tb);
#endif
            }
        }
        // end of a unit: reduce and store
        if (cur_s0 + S >= cur_hi) {
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    float sum = acc[i][c];
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    acc[i][c] = 0.f;
                    if (lane == 0 && i < nrow) {
                        const int r = cur_g * R + i;
                        if (P > 1) {
                            part[((size_t)cur_p * NC + c) * nr + r] = sum;
                        } else {
                            float* dst = y + (size_t)c * ldy + r0 + r;
                            *dst = mode ? *dst + sum : sum;
                        }
                    }
                }
        }
        if (!more) break;
    }
    if (P > 1 && cnt)
        sk_tail(cnt, part, P, NC, nr, R, y, ldy, r0, mode, job, nwarps, nunits, [&](long v) { return (int)(v / P); });
}

// Q8L, one column (q8l.cuh): unit = (group of R rows, split p of CPP consecutive 512-value chunks). All of a unit's
// weight loads are issued before the products. P == 1: y[r0 + r] (= or +=, mode); else partial sums part[p][r].
template <int R, int CPP>
__global__ void __launch_bounds__(128) k_q8l_mv1(const uint8_t* __restrict__ W, size_t rb, int r0, int nr,
                                                 const float* __restrict__ x, float* __restrict__ y, int mode,
                                                 float* __restrict__ part, int P, int* cnt) {
    const int lane = threadIdx.x & 31;
    const int u = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int ng = (nr + R - 1) / R;
    if (u >= ng * P) return;
    const int p = u / ng, g = u % ng;  // neighbouring warps: neighbouring rows, same chunks (x shared through L1)
    Q8Lw w[CPP][R];
#pragma unroll
    for (int k = 0; k < CPP; ++k)
#pragma unroll
        for (int r = 0; r < R; ++r)
            q8l_load(W + (size_t)(r0 + min(g * R + r, nr - 1)) * rb, p * CPP + k, lane, w[k][r]);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
    for (int k = 0; k < CPP; ++k) {
        float xv[16];
        q8l_x(x, p * CPP + k, lane, false, xv);
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] += q8l_dot(w[k][r], xv);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        const int row = g * R + r;
        if (lane == 0 && row < nr) {
            if (P > 1) part[(size_t)p * nr + row] = v;
            else {
                float* dst = y + r0 + row;
                *dst = mode ? *dst + v : v;
            }
        }
    }
    if (P > 1 && cnt)
        sk_tail(cnt, part, P, 1, nr, R, y, 0, r0, mode, u, 1L << 40, (long)ng * P, [&](long v) { return (int)(v % ng); });
}

__global__ void k_reduce(const float* __restrict__ part, int P, int nc, int nr, float* __restrict__ y, int ldy, int r0,
                         int mode) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    if (r >= nr) return;
    float s = 0.f;
    for (int p = 0; p < P; ++p) s += part[((size_t)p * nc + c) * nr + r];
    float* dst = y + (size_t)c * ldy + r0 + r;
    *dst = mode ? *dst + s : s;
}

constexpr int CNT_N = 1 << 18;
inline int* sk_cnt(long ngroups) {
    static const int on = env_int("SOLO_SK_FUSE", 0);  // off: edits -15% in the server, cause not found yet
    return on && scratch().cnt && ngroups <= CNT_N ? scratch().cnt : nullptr;
}
// decode scratch of the model this thread serves (scratch.h)
#define g_part (scratch().part)
#define g_part_n (scratch().part_n)
#define g_cnt (scratch().cnt)
#define g_xh (scratch().mv_xh)
#define g_xaux (scratch().mv_xaux)
#define g_xhl (scratch().mv_xhl)
#define g_xauxl (scratch().mv_xauxl)
template <int T>
__global__ void k_dequant(const uint8_t* __restrict__ W, size_t rb, int K, int r0, float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    const int sb = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (sb >= K / 256) return;
    float v[8];
    dq8<T>(W + (size_t)(r0 + r) * rb, sb, lane, v);
    float* o = out + (size_t)r * K + sb * 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = v[i];
}

// half2 test path: activations to fp16. One warp per (super-block, column): scale by 2^e so max |x| lands in
// [32, 64) (exact, power of two), round to fp16; write 2^-e and the fp32 sum of each lane's 8 values.
constexpr int H2_MAXC = 8, H2_MAXK = 16384;
__global__ void k_x_to_h(const float* __restrict__ x, int K, int nc, half* __restrict__ xh, float* __restrict__ xaux) {
    const int sb = blockIdx.x, c = blockIdx.y, lane = threadIdx.x, nsb = K / 256;
    const size_t o = (size_t)c * K + sb * 256 + lane * 8;
    const float4 a = __ldg((const float4*)(x + o)), b = __ldg((const float4*)(x + o) + 1);
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float m = 0.f, s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m = fmaxf(m, fabsf(v[i]));
        s += v[i];
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    int ex = 0;
    if (m > 0.f) frexpf(m, &ex);
    const int e = m > 0.f ? 6 - ex : 0;
    const float sc = ldexpf(1.0f, e);
    half2 h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(v[2 * i] * sc, v[2 * i + 1] * sc);
    *(uint4*)(xh + o) = *(const uint4*)h;
    if (lane == 0) xaux[c * nsb + sb] = ldexpf(1.0f, -e);
    xaux[nc * nsb + (size_t)c * (K / 8) + sb * 32 + lane] = s;
}

// the same conversion for the lane-sliced kernels, written in slice order: value p (chunk c, slice l, group g8,
// element e) at c*2048 + g8*256 + l*8 + e, so a warp's loads of one group are contiguous; sums per 8 likewise
__device__ __forceinline__ int ls_xperm(int p) {
    const int w = p % 2048;
    return p - w + ((w % 64) / 8) * 256 + (w / 64) * 8 + p % 8;
}
__global__ void k_x_to_h_ls(const float* __restrict__ x, int K, int nc, half* __restrict__ xh, float* __restrict__ xaux) {
    const int sb = blockIdx.x, c = blockIdx.y, lane = threadIdx.x, nsb = K / 256;
    const int p = sb * 256 + lane * 8;
    const size_t o = (size_t)c * K + p;
    const float4 a = __ldg((const float4*)(x + o)), b = __ldg((const float4*)(x + o) + 1);
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float m = 0.f, s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m = fmaxf(m, fabsf(v[i]));
        s += v[i];
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    int ex = 0;
    if (m > 0.f) frexpf(m, &ex);
    const int e = m > 0.f ? 6 - ex : 0;
    const float sc = ldexpf(1.0f, e);
    half2 h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(v[2 * i] * sc, v[2 * i + 1] * sc);
    const int q = ls_xperm(p);
    *(uint4*)(xh + (size_t)c * K + q) = *(const uint4*)h;
    if (lane == 0) xaux[c * nsb + sb] = ldexpf(1.0f, -e);
    xaux[nc * nsb + (size_t)c * (K / 8) + q / 8] = s;
}

// ---------------------------------------------------------------- lane-sliced layouts (ls.cuh)
#if defined(__CUDA_ARCH__) && defined(__USE_FAST_MATH__)
#error "ls.cuh kernels read quant fields as denormals: do not build with --use_fast_math (-ftz=true)"
#endif
// Single column: the warp keeps chunk c (gw % nch) for its lifetime, its lane's 64 activations in registers; units are
// rows, the next row's words are loaded before the current row is computed. With nch > 1 the chunks' sums go to
// part[c][row] and k_reduce adds them in chunk order.
constexpr int LS_BLOCKS = 224;
template <int T>
__global__ void __launch_bounds__(128) k_ls_mv1(const uint8_t* __restrict__ W, size_t rb, int K, int r0, int nr,
                                                const float* __restrict__ x, float* __restrict__ y, int mode,
                                                float* __restrict__ part, int* cnt) {
    const int lane = threadIdx.x & 31, nch = K / 2048;
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 5), nw = gridDim.x * 4;
    const int c = gw % nch, stride = nw / nch;
    float xs[64];
    {
        const float4* xp = (const float4*)(x + (size_t)c * 2048 + lane * 64);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 v = __ldg(xp + i);
            xs[4 * i] = v.x; xs[4 * i + 1] = v.y; xs[4 * i + 2] = v.z; xs[4 * i + 3] = v.w;
        }
    }
    float sx0 = 0.f, sx1 = 0.f;
    bool big = false;
    if constexpr (T == T_Q4L || T == T_Q5L) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            sx0 += xs[i];
            sx1 += xs[32 + i];
        }
        // scale 2^100, or 2^40 if the slice holds |x| >= 2^27 (x 2^100 would overflow); the sums are scaled back by
        // 2^(100-E) at the end, exact. Products stay normal for |q x| >= 2^-77 (smaller terms are below fp32 noise).
        float mx = 0.f;
#pragma unroll
        for (int i = 0; i < 64; ++i) mx = fmaxf(mx, fabsf(xs[i]));
        big = mx >= 0x1p27f;
        const float sc = big ? 0x1p40f : 0x1p100f;
#pragma unroll
        for (int i = 0; i < 64; ++i) xs[i] *= sc;
    }
    I4Tab tb;
    if constexpr (T == T_I4L) tb = i4_tab();
    int rr = gw / nch;
    if (rr >= nr || gw >= stride * nch) return;  // (warps past stride * nch would repeat rows)
    const uint8_t* Wc = W + (size_t)r0 * rb + (size_t)c * ls_chunk_bytes<T>();
    LSRow<T> s0, s1;
    ls_load<T>(Wc + (size_t)rr * rb, lane, s0);
    // one row: prefetch the next into nxt, compute cur; false at the end
    auto step = [&](const LSRow<T>& cur, LSRow<T>& nxt) {
        const int nx = rr + stride;
        if (nx < nr) ls_load<T>(Wc + (size_t)nx * rb, lane, nxt);
        float v = ls_dot1<T>(cur, xs, sx0, sx1, lane, tb, big);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) {
            if (nch > 1) {
                part[(size_t)c * nr + rr] = v;
            } else {
                float* dst = y + r0 + rr;
                *dst = mode ? *dst + v : v;
            }
        }
        rr = nx;
        return rr < nr;
    };
    while (step(s0, s1) && step(s1, s0)) {
    }
    if (nch > 1 && cnt)
        sk_tail(cnt, part, nch, 1, nr, 1, y, 0, r0, mode, gw / nch, stride, nr, [](long v) { return (int)v; });
}

// Windows of NC = 2..8 columns: unit = (row group of R rows, chunk); per 8-value group the activations of all columns
// are loaded once for the R rows. HX = 0: fp32 (qdot8 on the quant bytes); HX = 1: the half2 path of dotq_h (fp16
// activations scaled per (column, super-block), two fp16 partial sums of 4 products, fp32 scales and sums).
template <int T, int NC, int R, int HX>
__global__ void __launch_bounds__(128) k_ls_mvw(const uint8_t* __restrict__ W, size_t rb, int K, int r0, int nr,
                                                const float* __restrict__ x, float* __restrict__ y, int ldy, int mode,
                                                float* __restrict__ part, const float* __restrict__ xaux, int* cnt) {
    const int lane = threadIdx.x & 31, nch = K / 2048, nsb = K / 256;
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 5), nw = gridDim.x * 4;
    const int ng = (nr + R - 1) / R, nunits = ng * nch;
    I4Tab tb;
    if constexpr (T == T_I4L) tb = i4_tab();
    for (int u = gw; u < nunits; u += nw) {
        const int c = u % nch, g0 = (u / nch) * R;
        LSRow<T> s[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            ls_load<T>(W + (size_t)(r0 + min(g0 + r, nr - 1)) * rb + (size_t)c * ls_chunk_bytes<T>(), lane, s[r]);
        // per row: the two 32-value halves' scale and min (Q4L/Q5L, I4L) or d (Q6L)
        float dA[R][2], mA[R][2];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if constexpr (T == T_Q4L || T == T_Q5L) {
                const uint32_t D = s[r].q[T == T_Q4L ? 8 : 10];
                const float2 dm = ls_dm(D, lane);
                dA[r][0] = dm.x * (float)(D & 63);
                mA[r][0] = dm.y * (float)((D >> 6) & 63);
                dA[r][1] = dm.x * (float)((D >> 12) & 63);
                mA[r][1] = dm.y * (float)((D >> 18) & 63);
            } else if constexpr (T == T_Q6L) {
                dA[r][0] = __half2float(__ushort_as_half((unsigned short)s[r].x));
                dA[r][1] = mA[r][0] = mA[r][1] = 0.f;
            } else {
                const float d = ls_i4_d(s[r].x, lane);
                dA[r][0] = d * (float)((int)(s[r].x & 63) - 32);
                dA[r][1] = d * (float)((int)((s[r].x >> 6) & 63) - 32);
                mA[r][0] = mA[r][1] = 0.f;
            }
        }
        float acc[R][NC];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int cc = 0; cc < NC; ++cc) acc[r][cc] = 0.f;
        // The activation scale belongs to the lane's 256-value super-block; the eight g8 groups of the lane
        // stay inside it, so load it once per unit instead of once per g8.
        float xi0[NC];
        if constexpr (HX == 1) {
#pragma unroll
            for (int cc = 0; cc < NC; ++cc) xi0[cc] = __ldg(xaux + cc * nsb + c * 8 + lane / 4);
        }
        const int off0 = c * 2048 + lane * 64;
#pragma unroll
        for (int g8 = 0; g8 < 8; ++g8) {
            const int off = off0 + 8 * g8;
            if constexpr (HX == 0) {
                float xv[NC][8], sx[NC];
#pragma unroll
                for (int cc = 0; cc < NC; ++cc) load_x8<NC>(x, K, cc, off, xv[cc]);
                if constexpr (T == T_Q4L || T == T_Q5L) xsum8<NC>(xv, sx);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    uint32_t w0, w1;
                    ls_g8<T>(s[r], g8, tb, w0, w1);
                    float sq[NC];
                    qdot8<NC>(w0, w1, MAGIC + ls_off<T>(), xv, sq);
                    if constexpr (T == T_Q4L || T == T_Q5L) {
#pragma unroll
                        for (int cc = 0; cc < NC; ++cc) acc[r][cc] += dA[r][g8 / 4] * sq[cc] - mA[r][g8 / 4] * sx[cc];
                    } else if constexpr (T == T_Q6L) {
                        const float d = dA[r][0] * (float)(int8_t)(s[r].q[12] >> (8 * (g8 / 2)));
#pragma unroll
                        for (int cc = 0; cc < NC; ++cc) acc[r][cc] = fmaf(d, sq[cc], acc[r][cc]);
                    } else {
#pragma unroll
                        for (int cc = 0; cc < NC; ++cc) acc[r][cc] = fmaf(dA[r][g8 / 4], sq[cc], acc[r][cc]);
                    }
                }
            } else {
                const half* xh_base = (const half*)x;
                half2 xh[NC][4];
                float xi[NC], xs8[NC];
#pragma unroll
                for (int cc = 0; cc < NC; ++cc) {
                    const uint4 v = __ldg((const uint4*)(xh_base + (size_t)cc * K + c * 2048 + g8 * 256 + lane * 8));
                    xh[cc][0] = u2h2(v.x);
                    xh[cc][1] = u2h2(v.y);
                    xh[cc][2] = u2h2(v.z);
                    xh[cc][3] = u2h2(v.w);
                    xi[cc] = xi0[cc];
                    xs8[cc] = (T == T_Q4L || T == T_Q5L) ? __ldg(xaux + NC * nsb + (size_t)cc * (K / 8) + c * 256 + g8 * 32 + lane) : 0.f;
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    uint32_t w0, w1;
                    ls_g8<T>(s[r], g8, tb, w0, w1);
                    half2 q[4];
                    float sq[NC];
                    if constexpr (T == T_Q4L || T == T_Q5L) {
                        constexpr float QC = T == T_Q5L ? 16.0f : 8.0f;
                        hq8(w0, w1, __float2half2_rn(1024.0f + QC), q);
                        hdot8<NC>(q, xh, sq);
                        const float d1 = dA[r][g8 / 4], m1 = mA[r][g8 / 4];
#pragma unroll
                        for (int cc = 0; cc < NC; ++cc) acc[r][cc] += (d1 * xi[cc]) * sq[cc] + (QC * d1 - m1) * xs8[cc];
                    } else {
                        hq8(w0, w1, __float2half2_rn(1024.0f + ls_off<T>()), q);
                        hdot8<NC>(q, xh, sq);
                        const float d = T == T_Q6L ? dA[r][0] * (float)(int8_t)(s[r].q[12] >> (8 * (g8 / 2))) : dA[r][g8 / 4];
#pragma unroll
                        for (int cc = 0; cc < NC; ++cc) acc[r][cc] = fmaf(d * xi[cc], sq[cc], acc[r][cc]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int cc = 0; cc < NC; ++cc) {
                float v = acc[r][cc];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                const int row = g0 + r;
                if (lane == 0 && row < nr) {
                    if (nch > 1) {
                        part[((size_t)c * NC + cc) * nr + row] = v;
                    } else {
                        float* dst = y + (size_t)cc * ldy + r0 + row;
                        *dst = mode ? *dst + v : v;
                    }
                }
            }
    }
    if (nch > 1 && cnt)
        sk_tail(cnt, part, nch, NC, nr, R, y, ldy, r0, mode, gw, nw, nunits, [&](long v) { return (int)(v / nch); });
}

template <int T>
void launch_ls(const DW& W, int64_t r0, int64_t nr, const float* x, float* y, int nc, int ldy, int mode,
               cudaStream_t st) {
    // one lookup of this model's scratch for the whole call: the macros below are thread-local reads, and in a dlopen'd
    // library each one is a __tls_get_addr call. This runs once per weight matrix per token, so they add up.
    Scratch& S = scratch();
    const int K = (int)W.K, nch = K / 2048, nsb = K / 256;
    if (K % 2048) throw std::runtime_error("ls matvec: K must be a multiple of 2048");
    if (nch > 1 && (size_t)nch * nc * nr > S.part_n) {
        if (S.part) gpu_free(S.part);
        S.part_n = std::max((size_t)1 << 20, (size_t)nch * nc * nr);
        S.part = (float*)gpu_alloc(S.part_n * 4, "split-K sums (decode)");
    }
    static const int blocks = env_int("SOLO_LS_BLOCKS", LS_BLOCKS);
    // windows keep k_reduce: their finish (up to R x NC outputs x P parts in one lane) measured slower (edits -15%)
    int* cnt = nch > 1 && nc == 1 ? sk_cnt(nr) : nullptr;
    if (nc == 1) {
        k_ls_mv1<T><<<blocks, 128, 0, st>>>(W.d, W.row_bytes, K, (int)r0, (int)nr, x, y, mode, S.part, cnt);
    } else {
        static const int h2_on = env_int("SOLO_HALF2", 1), h2_minc = env_int("SOLO_HALF2_MINC", 2);
        const bool hx = h2_on && nc >= h2_minc && nc <= H2_MAXC && K <= H2_MAXK && S.mv_xh;
        if (hx) k_x_to_h_ls<<<dim3((unsigned)nsb, (unsigned)nc), 32, 0, st>>>(x, K, nc, S.mv_xhl, S.mv_xauxl);
        static const int ls_r = env_int("SOLO_LS_R", 8);  // Q6L 5-column head: 8-row groups fit in 227 registers
        const long units = (nr + 1) / 2 * nch;
        dim3 grid((unsigned)std::min<long>((units + 3) / 4, 4L * LS_BLOCKS));
        if (hx && T == T_Q6L && nc == 5 && ls_r == 8) {
            const long u8 = ((nr + 7) / 8) * nch;
            dim3 g8((unsigned)std::min<long>((u8 + 3) / 4, 4L * LS_BLOCKS));
            k_ls_mvw<T, 5, 8, 1><<<g8, 128, 0, st>>>(W.d, W.row_bytes, K, (int)r0, (int)nr, (const float*)S.mv_xhl, y,
                                                     ldy, mode, S.part, S.mv_xauxl, cnt);
        } else if (hx && T == T_Q6L && nc >= 2 && nc <= 4 && env_int("SOLO_HEAD_R8", 0) != 0) {
            const bool r8 = nc == 4;
            const int R = r8 ? 8 : 4;
            const long u = ((nr + R - 1) / R) * nch;
            dim3 g((unsigned)std::min<long>((u + 3) / 4, 4L * LS_BLOCKS));
            if (r8) {
                switch (nc) {
                    case 2: k_ls_mvw<T, 2, 8, 1><<<g, 128, 0, st>>>(W.d, W.row_bytes, K, (int)r0, (int)nr, (const float*)S.mv_xhl, y, ldy, mode, S.part, S.mv_xauxl, cnt); break;
                    case 3: k_ls_mvw<T, 3, 8, 1><<<g, 128, 0, st>>>(W.d, W.row_bytes, K, (int)r0, (int)nr, (const float*)S.mv_xhl, y, ldy, mode, S.part, S.mv_xauxl, cnt); break;
                    default: k_ls_mvw<T, 4, 8, 1><<<g, 128, 0, st>>>(W.d, W.row_bytes, K, (int)r0, (int)nr, (const float*)S.mv_xhl, y, ldy, mode, S.part, S.mv_xauxl, cnt); break;
                }
            } else {
                switch (nc) {
                    case 2: k_ls_mvw<T, 2, 4, 1><<<g, 128, 0, st>>>(W.d, W.row_bytes, K, (int)r0, (int)nr, (const float*)S.mv_xhl, y, ldy, mode, S.part, S.mv_xauxl, cnt); break;
                    case 3: k_ls_mvw<T, 3, 4, 1><<<g, 128, 0, st>>>(W.d, W.row_bytes, K, (int)r0, (int)nr, (const float*)S.mv_xhl, y, ldy, mode, S.part, S.mv_xauxl, cnt); break;
                    default: k_ls_mvw<T, 4, 4, 1><<<g, 128, 0, st>>>(W.d, W.row_bytes, K, (int)r0, (int)nr, (const float*)S.mv_xhl, y, ldy, mode, S.part, S.mv_xauxl, cnt); break;
                }
            }
        } else {
#define C(n) case n: if (hx) k_ls_mvw<T, n, 2, 1><<<grid, 128, 0, st>>>(W.d, W.row_bytes, K, (int)r0, (int)nr, (const float*)S.mv_xhl, y, ldy, mode, S.part, S.mv_xauxl, cnt); \
                     else k_ls_mvw<T, n, 2, 0><<<grid, 128, 0, st>>>(W.d, W.row_bytes, K, (int)r0, (int)nr, x, y, ldy, mode, S.part, nullptr, cnt); break;
        switch (nc) { C(2) C(3) C(4) C(5) C(6) C(7) C(8) default: throw std::runtime_error("ls matvec: bad ncols"); }
#undef C
        }
    }
    if (nch > 1 && !cnt)
        k_reduce<<<dim3((unsigned)((nr + 255) / 256), (unsigned)nc), 256, 0, st>>>(S.part, nch, nc, (int)nr, y, ldy,
                                                                                (int)r0, mode);
}


// Q4_0 lane-sliced matvec (single column). The layout is made at load for the MTP draft head: two 32-value
// Q4_0 blocks per lane, q nibbles reordered so eight consecutive weights live in one 32-bit word.
__device__ __forceinline__ float q40_dot(const LSRow<T_Q4L>& s, uint32_t sc, const float* xs, const I4Tab& tb) {
    const float d0 = __half2float(*(const __half*)&sc);
    const float d1 = __half2float(*((const __half*)&sc + 1));
    float acc = 0.f;
#pragma unroll
    for (int g8 = 0; g8 < 8; ++g8) {
        float xv[1][8];
#pragma unroll
        for (int k = 0; k < 8; ++k) xv[0][k] = xs[g8 * 8 + k];
        uint32_t w0, w1;
        ls_g8<T_Q4L>(s, g8, tb, w0, w1);
        float sq[1], sx[1];
        qdot8<1>(w0, w1, MAGIC, xv, sq);
        xsum8<1>(xv, sx);
        acc += (g8 < 4 ? d0 : d1) * (sq[0] - 8.f * sx[0]);
    }
    return acc;
}

__global__ void __launch_bounds__(128) k_q40l_mv1(const uint8_t* __restrict__ W, size_t rb, int K, int r0, int nr,
                                                 const float* __restrict__ x, float* __restrict__ y, int mode,
                                                 float* __restrict__ part) {
    const int lane = threadIdx.x & 31, nch = K / 2048;
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 5), nw = gridDim.x * 4;
    const int c = gw % nch, stride = nw / nch;
    float xs[64];
    {
        const float4* xp = (const float4*)(x + (size_t)c * 2048 + lane * 64);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 v = __ldg(xp + i);
            xs[4 * i] = v.x; xs[4 * i + 1] = v.y; xs[4 * i + 2] = v.z; xs[4 * i + 3] = v.w;
        }
    }
    int rr = gw / nch;
    if (rr >= nr || gw >= stride * nch) return;
    const uint8_t* Wc = W + (size_t)r0 * rb + (size_t)c * 1152;
    const I4Tab tb = i4_tab();
    LSRow<T_Q4L> s0, s1;
    const auto load = [&](int r, LSRow<T_Q4L>& s, uint32_t& sc) {
        const uint8_t* p = Wc + (size_t)r * rb;
        const uint4 a = *(const uint4*)(p + lane * 16);
        const uint4 b = *(const uint4*)(p + 512 + lane * 16);
        s.q[0]=a.x; s.q[1]=a.y; s.q[2]=a.z; s.q[3]=a.w;
        s.q[4]=b.x; s.q[5]=b.y; s.q[6]=b.z; s.q[7]=b.w;
        sc = *(const uint32_t*)(p + 1024 + lane * 4);
    };
    uint32_t sc0 = 0, sc1 = 0;
    load(rr, s0, sc0);
    auto step = [&](const LSRow<T_Q4L>& cur, uint32_t sc, LSRow<T_Q4L>& nxt, uint32_t& nsc) {
        const int nx = rr + stride;
        if (nx < nr) load(nx, nxt, nsc);
        float v = q40_dot(cur, sc, xs, tb);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) {
            if (nch > 1) part[(size_t)c * nr + rr] = v;
            else {
                float* dst = y + r0 + rr;
                *dst = mode ? *dst + v : v;
            }
        }
        rr = nx;
        return rr < nr;
    };
    while (step(s0, sc0, s1, sc1) && step(s1, sc1, s0, sc0)) {}
}

template <int T>
void launch_mv(const DW& W, int64_t r0, int64_t nr, const float* x, float* y, int nc, int ldy, int mode,
               const int* ids, int Me, int xdiv,
               cudaStream_t st, int* p_out = nullptr) {
    Scratch& S = scratch();  // one thread-local lookup per call, not per use (see launch_ls)
    if constexpr (T == T_Q40L) {
        if (ids || p_out || nc != 1) throw std::runtime_error("Q40L matvec: single column only");
        if (W.K % 2048) throw std::runtime_error("Q40L matvec: K must be a multiple of 2048");
        const int nch = (int)(W.K / 2048);
        if (nch > 1 && (size_t)nch * nr > S.part_n) {
            if (S.part) gpu_free(S.part);
            S.part_n = std::max((size_t)1 << 20, (size_t)nch * nr);
            S.part = (float*)gpu_alloc(S.part_n * 4, "Q40L split-K sums");
        }
        const int blocks = env_int("SOLO_Q40L_BLOCKS", LS_BLOCKS);
        const long units = (long)nr * nch;
        dim3 grid((unsigned)std::min<long>((units + 3) / 4, blocks));
        k_q40l_mv1<<<grid, 128, 0, st>>>(W.d, W.row_bytes, (int)W.K, (int)r0, (int)nr, x, y, mode, S.part);
        CK(cudaGetLastError());
        if (nch > 1)
            k_reduce<<<dim3((unsigned)((nr + 255) / 256), 1), 256, 0, st>>>(S.part, nch, 1, (int)nr, y, ldy,
                                                                           (int)r0, mode);
        return;
    }
    if constexpr (ls_type<T>()) {
        if (ids || p_out) throw std::runtime_error("ls matvec: no expert or partial-sum use");
        launch_ls<T>(W, r0, nr, x, y, nc, ldy, mode, st);
        return;
    } else {
    static const int q8l_mv = env_int("SOLO_Q8L_MV", 1);
    if constexpr (T == T_Q8L) {
        if (q8l_mv && nc == 1 && !ids && W.K % 512 == 0) {
            const int nch = (int)(W.K / 512);
            const int CPP = nch % 2 == 0 ? 2 : 1;
            const int P = nch / CPP;
            const int R = (nr >= 1024 && W.K >= 1024) ? 4 : (nr >= 256 ? 2 : 1);
            if (P > 1 && (size_t)P * nr > S.part_n) {
                if (S.part) gpu_free(S.part);
                S.part_n = std::max((size_t)1 << 20, (size_t)P * nr);
                S.part = (float*)gpu_alloc(S.part_n * 4, "split-K sums (decode)");
            }
            float* yy = y;
            int rr0 = (int)r0;
            if (p_out && P == 1) {
                yy = S.part;
                rr0 = 0;
            }
            const long units = (nr + R - 1) / R * P;
            const unsigned grid = (unsigned)((units + 3) / 4);
            int* cnt = P > 1 && !p_out ? sk_cnt((nr + R - 1) / R) : nullptr;
#define Q8C(r, c) k_q8l_mv1<r, c><<<grid, 128, 0, st>>>(W.d, W.row_bytes, rr0, (int)nr, x, yy, mode, S.part, P, cnt)
            if (R == 4) { if (CPP == 2) Q8C(4, 2); else Q8C(4, 1); }
            else if (R == 2) { if (CPP == 2) Q8C(2, 2); else Q8C(2, 1); }
            else { if (CPP == 2) Q8C(1, 2); else Q8C(1, 1); }
            if (p_out) *p_out = P;
            else if (P > 1 && !cnt)
                k_reduce<<<dim3((unsigned)((nr + 255) / 256), 1), 256, 0, st>>>(S.part, P, 1, (int)nr, y, ldy, (int)r0, mode);
            return;
#undef Q8C
        }
    }
    static const int staged = env_int("SOLO_MV_STAGED", 1);
    if (staged && W.row_bytes % 4 == 0 && ((uintptr_t)W.d & 3) == 0) {
        const int nsb = (int)(W.K / 256);
        static const int r_force = env_int("SOLO_MV_R", 0);
        int R = (nr >= 8192 && nc > 1) ? 4 : (nr >= 2048 ? 2 : 1);
        if (r_force) R = std::min(R, r_force);
        static const int r_wide = env_int("SOLO_MV_RWIDE", 4);
        if (nc > 4) R = std::min(R, r_wide);
        const int64_t warps = (nr + R - 1) / R;
        int P = 1;
        if (warps < 2048 && nsb >= 8) P = std::min(nsb / 4, (int)((2048 + warps - 1) / warps));
        P = std::max(1, std::min(P, 8));
        if (P > 1 && (size_t)P * nc * nr > S.part_n) {
            if (S.part) gpu_free(S.part);
            S.part_n = std::max((size_t)1 << 20, (size_t)P * nc * nr);
            S.part = (float*)gpu_alloc(S.part_n * 4, "split-K sums (decode)");
        }
        if (p_out && P == 1) {
            y = S.part;
            ldy = (int)nr;
        }
        const long nunits = warps * P;
        int* cnt = P > 1 && !p_out && nc == 1 ? sk_cnt(warps) : nullptr;
        static const int max_blocks = env_int("SOLO_MV_BLOCKS", 392);
        // short rows: every row group its own warp (a persistent loop never fills its pipeline on 1-2 super-blocks)
        const long cap = W.K <= 512 ? (1L << 30) : max_blocks;
        dim3 grid((unsigned)std::min<long>((nunits + SWPB - 1) / SWPB, cap));
        static const int xs_on = env_int("SOLO_MV_XSM", 0);
        const size_t xbytes = (size_t)nc * W.K * 4;
        const int xsm = xs_on && !ids && xbytes <= 20480 ? 1 : 0;
        static const int h2_on = env_int("SOLO_HALF2", 1), h2_minc = env_int("SOLO_HALF2_MINC", 2);
        if constexpr (h2_type<T>()) {
            if (h2_on && nc >= h2_minc && !ids && nc <= H2_MAXC && W.K <= H2_MAXK && S.mv_xh) {
                k_x_to_h<<<dim3((unsigned)nsb, (unsigned)nc), 32, 0, st>>>(x, (int)W.K, nc, S.mv_xh, S.mv_xaux);
#define C(n, r) case n: k_matvec_p<T, n, r, 1><<<grid, SWPB * 32, 0, st>>>(W.d, W.row_bytes, (int)W.K, (int)r0, (int)nr, (const float*)S.mv_xh, y, ldy, mode, S.part, P, nullptr, 1, 1, 0, S.mv_xaux, cnt); break;
                if (R == 4) {
                    switch (nc) { C(1, 4) C(2, 4) C(3, 4) C(4, 4) C(5, 4) C(6, 4) C(7, 4) C(8, 4) default: throw std::runtime_error("matvec: bad ncols"); }
                } else if (R == 2) {
                    switch (nc) { C(1, 2) C(2, 2) C(3, 2) C(4, 2) C(5, 2) C(6, 2) C(7, 2) C(8, 2) default: throw std::runtime_error("matvec: bad ncols"); }
                } else {
                    switch (nc) { C(1, 1) C(2, 1) C(3, 1) C(4, 1) C(5, 1) C(6, 1) C(7, 1) C(8, 1) default: throw std::runtime_error("matvec: bad ncols"); }
                }
#undef C
                if (p_out) {
                    *p_out = P;
                } else if (P > 1 && !cnt)
                    k_reduce<<<dim3((unsigned)((nr + 255) / 256), (unsigned)nc), 256, 0, st>>>(S.part, P, nc, (int)nr, y,
                                                                                            ldy, (int)r0, mode);
                return;
            }
        }
#define C(n, r) case n: k_matvec_p<T, n, r><<<grid, SWPB * 32, xsm ? xbytes : 0, st>>>(W.d, W.row_bytes, (int)W.K, (int)r0, (int)nr, x, y, ldy, mode, S.part, P, ids, Me, xdiv, xsm, nullptr, cnt); break;
        if (R == 4) {
            switch (nc) { C(1, 4) C(2, 4) C(3, 4) C(4, 4) C(5, 4) C(6, 4) C(7, 4) C(8, 4) default: throw std::runtime_error("matvec: bad ncols"); }
        } else if (R == 2) {
            switch (nc) { C(1, 2) C(2, 2) C(3, 2) C(4, 2) C(5, 2) C(6, 2) C(7, 2) C(8, 2) default: throw std::runtime_error("matvec: bad ncols"); }
        } else {
            switch (nc) { C(1, 1) C(2, 1) C(3, 1) C(4, 1) C(5, 1) C(6, 1) C(7, 1) C(8, 1) default: throw std::runtime_error("matvec: bad ncols"); }
        }
#undef C
        if (p_out) {
            *p_out = P;  // the caller reads the partial sums from S.part
        } else if (P > 1 && !cnt)
            k_reduce<<<dim3((unsigned)((nr + 255) / 256), (unsigned)nc), 256, 0, st>>>(S.part, P, nc, (int)nr, y, ldy,
                                                                                    (int)r0, mode);
        return;
    }
    dim3 grid((unsigned)((nr + WPB - 1) / WPB));
    switch (nc) {
#define C(n) case n: k_matvec<T, n><<<grid, WPB * 32, 0, st>>>(W.d, W.row_bytes, (int)W.K, (int)r0, (int)nr, x, y, ldy, mode); break;
        C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8)
#undef C
        default: throw std::runtime_error("matvec: ncols must be 1..8");
    }
    }
}

}  // namespace

#define SOLO_TYPE_SWITCH(t, F, ...)                                                              \
    switch (t) {                                                                                 \
        case T_F32: F<T_F32>(__VA_ARGS__); break;                                                \
        case T_F16: F<T_F16>(__VA_ARGS__); break;                                                \
        case T_BF16: F<T_BF16>(__VA_ARGS__); break;                                              \
        case T_Q4_0: F<T_Q4_0>(__VA_ARGS__); break;                                              \
        case T_Q40L: F<T_Q40L>(__VA_ARGS__); break;                                              \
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
        default: throw std::runtime_error(fmt("unsupported weight type %u", (unsigned)t));       \
    }

void matvec_rows(const DW& W, int64_t r0, int64_t nr, const float* x, float* y, int ncols, int ldy, int mode,
                 cudaStream_t st) {
    if (W.K % 256) throw std::runtime_error("matvec: K must be a multiple of 256");
    SOLO_TYPE_SWITCH(W.type, launch_mv, W, r0, nr, x, y, ncols, ldy, mode, nullptr, 1, 1, st);
    CK(cudaGetLastError());
}

void matvec(const DW& W, const float* x, float* y, int ncols, int ldy, int mode, cudaStream_t st) {
    matvec_rows(W, 0, W.M * W.E, x, y, ncols, ldy, mode, st);
}

namespace {
template <int T>
void launch_dq(const DW& W, int64_t r0, int64_t nr, float* out, cudaStream_t st) {
    dim3 grid((unsigned)((W.K / 256 + WPB - 1) / WPB), (unsigned)nr);
    k_dequant<T><<<grid, WPB * 32, 0, st>>>(W.d, W.row_bytes, (int)W.K, (int)r0, out);
}
}  // namespace

void dequant_rows(const DW& W, int64_t r0, int64_t nr, float* out, cudaStream_t st) {
    if (W.K % 256) throw std::runtime_error("dequant: K must be a multiple of 256");
    SOLO_TYPE_SWITCH(W.type, launch_dq, W, r0, nr, out, st);
    CK(cudaGetLastError());
}

}  // namespace solo

namespace solo {

// y[slot*M + r] = W_{ids[slot]}[r] . x[slot / xdiv] for slot < nslots (expert rows through the routing table)
void matvec_experts(const DW& W, const int* ids, int nslots, const float* x, int xdiv, float* y, cudaStream_t st) {
    if (W.K % 256) throw std::runtime_error("matvec: K must be a multiple of 256");
    const int64_t nr = (int64_t)nslots * W.M;
    SOLO_TYPE_SWITCH(W.type, launch_mv, W, 0, nr, x, y, 1, (int)nr, 0, ids, (int)W.M, xdiv, st);
    CK(cudaGetLastError());
}

}  // namespace solo

namespace solo {
size_t matvec_vram() {
    const size_t a = (size_t)H2_MAXC * H2_MAXK * 2, b = (size_t)H2_MAXC * (H2_MAXK / 256 + H2_MAXK / 8) * 4;
    return 2 * (gpu_round(a) + gpu_round(b)) + gpu_round((size_t)4 << 20) + gpu_round((size_t)CNT_N * 4);
}
void matvec_init() {
    Scratch& s = scratch();
    if (!s.mv_xh) {
        s.mv_xh = (half*)gpu_alloc((size_t)H2_MAXC * H2_MAXK * 2, "decode scratch");
        s.mv_xaux = (float*)gpu_alloc((size_t)H2_MAXC * (H2_MAXK / 256 + H2_MAXK / 8) * 4, "decode scratch");
        s.mv_xhl = (half*)gpu_alloc((size_t)H2_MAXC * H2_MAXK * 2, "decode scratch");
        s.mv_xauxl = (float*)gpu_alloc((size_t)H2_MAXC * (H2_MAXK / 256 + H2_MAXK / 8) * 4, "decode scratch");
    }
    if (!s.part) {
        s.part_n = (size_t)1 << 20;  // the largest use is 8 parts x 8 columns x 8,192 rows
        s.part = (float*)gpu_alloc(s.part_n * 4, "split-K sums (decode)");
    }
    if (!s.cnt) {
        s.cnt = (int*)gpu_alloc((size_t)CNT_N * 4, "decode scratch");
        CK(cudaMemset(s.cnt, 0, (size_t)CNT_N * 4));
    }
}
}  // namespace solo

namespace solo {
// W x into split-K partial sums: returns the part count P; part p of column c, row r at part[(p*ncols + c)*M + r]
int matvec_partials(const DW& W, const float* x, int ncols, const float** part, cudaStream_t st) {
    if (W.K % 256) throw std::runtime_error("matvec: K must be a multiple of 256");
    int P = 1;
    SOLO_TYPE_SWITCH(W.type, launch_mv, W, 0, W.M, x, nullptr, ncols, (int)W.M, 0, nullptr, 1, 1, st, &P);
    CK(cudaGetLastError());
    *part = scratch().part;
    return P;
}
}  // namespace solo

namespace solo {
namespace {
template <int LT>
void ls_pack_launch(const uint8_t* src, uint8_t* dst, int64_t K, int64_t M, cudaStream_t st) {
    const long n = (long)M * (K / 64);
    k_ls_pack<LT><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(src, dst, (int)K, (long)M);
}
}  // namespace

// Re-arranges W (type Q4_K/Q5_K/Q6_K/IQ4_XS, K % 2048 == 0) in place into its lane-sliced type and checks that the
// first and last 32 rows dequantize to the same floats bit for bit. Returns the new type.
__global__ void k_ls_denorm_test(float* out) {
    // a quant field read as a denormal times a scaled activation, as in ls_dot1: must be 13 * 1.5 * 2^-49 exactly
    volatile uint32_t bits = 13u;
    volatile float xs = 1.5f * 0x1p100f;
    out[0] = fmaf(__uint_as_float(bits), xs, 0.f) * 0x1p49f;
}

uint32_t ls_repack(uint32_t type, uint8_t* d, int64_t K, int64_t M, cudaStream_t st) {
    static bool tested = false;
    if (!tested) {  // the Q4L/Q5L kernels need denormal operands (built with -ftz=false; a flush would zero weights)
        float* dv;
        float hv = 0.f;
        dv = (float*)gpu_tmp(4);
        k_ls_denorm_test<<<1, 1, 0, st>>>(dv);
        CK(cudaMemcpyAsync(&hv, dv, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        gpu_tmp_free(dv);
        if (hv != 19.5f) throw std::runtime_error(fmt("ls: denormal operands are flushed (got %g); build with -ftz=false", hv));
        tested = true;
    }
    const uint32_t lt = ls_of(type) ? ls_of(type) : q8l_of(type);
    if (!lt || (lt != T_Q8L && K % 2048) || K % 256) throw std::runtime_error("ls_repack: unsupported");
    const size_t rb = row_bytes(type, K);
    const int64_t nck = std::min<int64_t>(M, 32);
    float* a = (float*)gpu_tmp(2 * nck * K * 4);
    float* b = (float*)gpu_tmp(2 * nck * K * 4);
    DW o;
    o.type = type; o.K = K; o.M = M; o.d = d; o.row_bytes = rb;
    dequant_rows(o, 0, nck, a, st);
    dequant_rows(o, M - nck, nck, a + nck * K, st);
    // each row is re-arranged within its own bytes: in slabs through a scratch copy
    const int64_t slab = std::min<int64_t>(M, std::max<int64_t>(1, (int64_t)(LOAD_SLAB / rb)));
    uint8_t* tmp = (uint8_t*)gpu_tmp((size_t)slab * rb);
    for (int64_t r0 = 0; r0 < M; r0 += slab) {
        const int64_t m = std::min(slab, M - r0);
        uint8_t* p = d + (size_t)r0 * rb;
        CK(cudaMemcpyAsync(tmp, p, (size_t)m * rb, cudaMemcpyDeviceToDevice, st));
        switch (lt) {
            case T_Q4L: ls_pack_launch<T_Q4L>(tmp, p, K, m, st); break;
            case T_Q5L: ls_pack_launch<T_Q5L>(tmp, p, K, m, st); break;
            case T_Q6L: ls_pack_launch<T_Q6L>(tmp, p, K, m, st); break;
            case T_Q8L: {
                const long n = (long)m * (K / 256);
                k_q8l_pack<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(tmp, p, (int)K, (long)m);
                break;
            }
            default: ls_pack_launch<T_I4L>(tmp, p, K, m, st); break;
        }
    }
    CK(cudaGetLastError());
    DW l = o;
    l.type = lt; l.d = d;
    dequant_rows(l, 0, nck, b, st);
    dequant_rows(l, M - nck, nck, b + nck * K, st);
    std::vector<uint32_t> ha(2 * nck * K), hb(2 * nck * K);
    CK(cudaMemcpyAsync(ha.data(), a, ha.size() * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(hb.data(), b, hb.size() * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    gpu_tmp_free(tmp);
    gpu_tmp_free(a);
    gpu_tmp_free(b);
    if (memcmp(ha.data(), hb.data(), ha.size() * 4) != 0)
        throw std::runtime_error(fmt("ls_repack: %s rows differ after re-arrangement", qinfo(type).name));
    return lt;
}
}  // namespace solo
