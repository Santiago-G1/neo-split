// Project Neo: half2 prompt GEMM (SOLO_GEMM_H2, DEFAULT on since 2026-12-09, chosen after quality gates; =0 is the fp32 fallback). Included by gemm.cu only.
//
// What is fp16 and why it cannot overflow:
// - Weights: every value is written as d * q - m with q an integer, |q| <= 128, so q is exact in fp16. d (the
//   per-32 or per-16 block scale, times the super-block scale) and m (Q4_K/Q5_K min) stay fp32. IQ1_M uses
//   q' = 8 (q + delta) in [-9, 9] and d' = d / 8 (exact).
// - Activations: per (row, 256-value block) the fp32 values are scaled by a power of two 2^s so the block's largest
//   |x| is in [8, 16), then rounded to fp16 (the only rounding of x). 2^-s is kept in fp32.
// - Sums: per thread, half2 accumulators (two output rows x one token) take 16 products each, one per k of a
//   16-value slice (every scale boundary is a multiple of 16), then are converted to fp32 and cleared. Bound:
//   16 * 128 * 16 = 32768 < 65504 (fp16 max), with room for the rounding of the 16 steps.
// - fp32: per slice t += d * h (- m * sum of the slice's 16 scaled fp32 activations, computed in fp32 from the
//   unrounded x); per 256-value block acc += 2^-s * t (power-of-two scaling, exact); split-K partials and the row
//   outputs as in the fp32 GEMM.
#pragma once
#include <cuda_fp16.h>

#if defined(__CUDA_ARCH__) && defined(__USE_FAST_MATH__)
#error "gemmh.cuh: fp16 activations may be subnormal and the denormal guards apply: do not build with --use_fast_math"
#endif

namespace solo {

template <int T> __host__ __device__ constexpr bool gh_type() {
    return T == T_Q8_0 || T == T_Q8L || T == T_Q4_K || T == T_Q5_K || T == T_Q6_K || T == T_IQ4_XS || T == T_Q4L ||
           T == T_Q5L || T == T_Q6L || T == T_I4L || T == T_IQ2_XXS || T == T_IQ2_XS || T == T_IQ2_S ||
           T == T_IQ3_XXS || T == T_IQ3_S || T == T_IQ1_M || T == T_I3L || T == T_I3L8 || d2_type<T>();
}
// SOLO_GH_FLUSH=32 build: fp16 partials of up to 32 terms (one per k of a per-32 scale block), activations in
// [4, 8): |sum| < 32 * 128 * 8 = 32768. Types with per-16 scales still flush every 16 terms.
#ifndef SOLO_GH_FLUSH
#define SOLO_GH_FLUSH 32
#endif
#if SOLO_GH_FLUSH == 32
#define GH_XEXP 3
#else
#define GH_XEXP 4
#endif
template <int T> __host__ __device__ constexpr int gh_flush() {
    return (SOLO_GH_FLUSH == 32 && !(T == T_Q6_K || T == T_Q6L || T == T_IQ2_XS || T == T_IQ2_S || T == T_IQ1_M || T == T_2XSL || T == T_2SL)) ? 32 : 16;
}
template <int T> __host__ __device__ constexpr bool gh_min() {
    return T == T_Q4_K || T == T_Q5_K || T == T_Q4L || T == T_Q5L;
}

// values [256 sb + 8 j, +8) as d * q[e] - m (q integers, |q| <= 128); the same d, m and products as dq8/dq8t
template <int T>
__device__ __forceinline__ void dqi(const uint8_t* __restrict__ row, int sb, int j, int* q, float& d, float& m,
                                    const QTab& tb) {
    m = 0.f;
    const int il = j % 4, ib = j / 4;
    if constexpr (T == T_Q8_0) {
        const block_q8_0* b = (const block_q8_0*)row + sb * 8 + j / 4;
        d = __half2float(b->d);
        const int8_t* qq = b->qs + (j % 4) * 8;
#pragma unroll
        for (int e = 0; e < 8; ++e) q[e] = (int)qq[e];
    } else if constexpr (T == T_Q8L) {
        const uint8_t* b = row + (size_t)sb * 272;
        d = __half2float(((const __half*)(b + 256))[j / 4]);
        const uint2 w = *(const uint2*)(b + 8 * j);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            q[e] = (int)(int8_t)(w.x >> (8 * e));
            q[e + 4] = (int)(int8_t)(w.y >> (8 * e));
        }
    } else if constexpr (T == T_Q4_K || T == T_Q5_K) {
        using BT = std::conditional_t<T == T_Q4_K, block_q4_K, block_q5_K>;
        const BT* x = (const BT*)row + sb;
        const int g = j / 8, w = (j % 8) * 8, hi = w >= 32, l = w & 31;
        const float dall = __low2float(x->dm), dmin = __high2float(x->dm);
        uint8_t sc, mm;
        k4_scale_min(2 * g + hi, x->scales, sc, mm);
        d = dall * sc;
        m = dmin * mm;
        const uint8_t* ql = x->qs + 32 * g + l;
        if constexpr (T == T_Q4_K) {
#pragma unroll
            for (int e = 0; e < 8; ++e) q[e] = (int)(hi ? (ql[e] >> 4) : (ql[e] & 0xF));
        } else {
            const uint8_t* qh = x->qh + l;
            const uint8_t hm = 1 << (2 * g + hi);
#pragma unroll
            for (int e = 0; e < 8; ++e) q[e] = (int)((hi ? (ql[e] >> 4) : (ql[e] & 0xF)) + (qh[e] & hm ? 16 : 0));
        }
    } else if constexpr (T == T_Q6_K) {
        const block_q6_K* x = (const block_q6_K*)row + sb;
        const int ip = j / 16, qq = (j % 16) / 4, l = (j % 4) * 8;
        const uint8_t* ql = x->ql + 64 * ip + (qq & 1) * 32 + l;
        const uint8_t* qh = x->qh + 32 * ip + l;
        const int shift = 2 * qq;
        const int8_t* sc = x->scales + 8 * ip + 2 * qq;
        d = __half2float(x->d) * sc[l / 16];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int low = qq < 2 ? (ql[e] & 0xF) : (ql[e] >> 4);
            q[e] = (int)((int8_t)(low | (((qh[e] >> shift) & 3) << 4)) - 32);
        }
    } else if constexpr (T == T_IQ4_XS) {
        const block_iq4_xs* x = (const block_iq4_xs*)row + sb;
        const int w = il * 8, hi = w >= 16;
        const uint8_t* q4 = x->qs + 16 * ib + (w & 15);
        d = (float)x->d * ((((x->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x->scales_h >> 2 * ib) & 3) << 4)) - 32);
#pragma unroll
        for (int e = 0; e < 8; ++e) q[e] = (int)tb.kv[hi ? (q4[e] >> 4) : (q4[e] & 0xf)];
    } else if constexpr (T == T_Q4L) {
        SOLO_LS_DQ_HEAD(T_Q4L)
        const uint32_t qw = ls_wldg<T_Q4L>(base, l, g8);
        const uint32_t D = ls_wldg<T_Q4L>(base, l, 8), dd = ls_dd((const uint32_t*)(base + 1024), l);
        const half2 dm = *(const half2*)&dd;
        const int h = g8 / 4;
        d = __low2float(dm) * (uint8_t)((D >> (12 * h)) & 63);
        m = __high2float(dm) * (uint8_t)((D >> (12 * h + 6)) & 63);
#pragma unroll
        for (int e = 0; e < 8; ++e) q[e] = (int)(int)((qw >> (4 * e)) & 0xF);
    } else if constexpr (T == T_Q5L) {
        SOLO_LS_DQ_HEAD(T_Q5L)
        const int bit0 = 40 * g8, w0 = bit0 / 32;
        const uint32_t qw[2] = {ls_wldg<T_Q5L>(base, l, w0), ls_wldg<T_Q5L>(base, l, w0 + 1)};
        const uint32_t D = ls_wldg<T_Q5L>(base, l, 10), dd = ls_dd((const uint32_t*)(base + 1280), l);
        const half2 dm = *(const half2*)&dd;
        const int h = g8 / 4;
        d = __low2float(dm) * (uint8_t)((D >> (12 * h)) & 63);
        m = __high2float(dm) * (uint8_t)((D >> (12 * h + 6)) & 63);
#pragma unroll
        for (int e = 0; e < 8; ++e) q[e] = (int)(int)ls_field(qw, bit0 % 32 + 5 * e, 5);
    } else if constexpr (T == T_Q6L) {
        SOLO_LS_DQ_HEAD(T_Q6L)
        const int bit0 = 48 * g8, w0 = bit0 / 32;
        const uint32_t qw[2] = {ls_wldg<T_Q6L>(base, l, w0), ls_wldg<T_Q6L>(base, l, w0 + 1)};
        const float dsb = __half2float(((const __half*)(base + 13 * 128))[l / 4]);
        const int8_t sc = (int8_t)(ls_wldg<T_Q6L>(base, l, 12) >> (8 * (g8 / 2)));
        d = dsb * sc;
#pragma unroll
        for (int e = 0; e < 8; ++e) q[e] = (int)((int8_t)ls_field(qw, bit0 % 32 + 6 * e, 6) - 32);
    } else if constexpr (T == T_I4L) {
        SOLO_LS_DQ_HEAD(T_I4L)
        const uint32_t qw = ls_wldg<T_I4L>(base, l, g8);
        const uint16_t* aux = (const uint16_t*)(base + 8 * 128);
        const uint2 a4 = *(const uint2*)(aux + (l & ~3));
        const uint32_t dbits = ((a4.x >> 12) & 0xF) | ((a4.x >> 28) << 4) | (((a4.y >> 12) & 0xF) << 8) | ((a4.y >> 28) << 12);
        const int sc = (aux[l] >> (6 * (g8 / 4))) & 63;
        d = (float)__ushort_as_half((unsigned short)dbits) * (sc - 32);
#pragma unroll
        for (int e = 0; e < 8; ++e) q[e] = (int)__ldg(kvalues_iq4nl + ((qw >> (4 * e)) & 0xF));
    } else if constexpr (T == T_IQ2_XXS) {
        const block_iq2_xxs* x = (const block_iq2_xxs*)row + sb;
        const uint16_t* q2 = x->qs + 4 * ib;
        const uint2 gv = ((const uint2*)tb.g)[((const uint8_t*)q2)[il]];
        const uint8_t* grid = (const uint8_t*)&gv;
        const uint32_t aux32 = q2[2] | (q2[3] << 16);
        d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.25f;
        const uint8_t signs = tb.ks[(aux32 >> 7 * il) & 127];
#pragma unroll
        for (int e = 0; e < 8; ++e) q[e] = (signs >> e) & 1 ? -(int)grid[e] : (int)grid[e];
    } else if constexpr (T == T_IQ2_XS) {
        const block_iq2_xs* x = (const block_iq2_xs*)row + sb;
        const uint16_t qv = x->qs[4 * ib + il];
        const uint2 gv = ((const uint2*)tb.g)[qv & 511];
        const uint8_t* grid = (const uint8_t*)&gv;
        d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        const uint8_t signs = tb.ks[qv >> 9];
#pragma unroll
        for (int e = 0; e < 8; ++e) q[e] = (signs >> e) & 1 ? -(int)grid[e] : (int)grid[e];
    } else if constexpr (T == T_IQ2_S) {
        const block_iq2_s* x = (const block_iq2_s*)row + sb;
        const uint2 gv = ((const uint2*)tb.g)[x->qs[4 * ib + il] | ((x->qh[ib] << (8 - 2 * il)) & 0x300)];
        const uint8_t* grid = (const uint8_t*)&gv;
        d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        const uint8_t signs = x->qs[QK_K / 8 + 4 * ib + il];
#pragma unroll
        for (int e = 0; e < 8; ++e) q[e] = (signs >> e) & 1 ? -(int)grid[e] : (int)grid[e];
    } else if constexpr (T == T_IQ3_XXS) {
        const block_iq3_xxs* x = (const block_iq3_xxs*)row + sb;
        const uint8_t* q3 = x->qs + 8 * ib;
        const uint16_t* gas = (const uint16_t*)(x->qs + QK_K / 4) + 2 * ib;
        const uint32_t g1v = tb.g[q3[2 * il + 0]], g2v = tb.g[q3[2 * il + 1]];
        const uint8_t* grid1 = (const uint8_t*)&g1v;
        const uint8_t* grid2 = (const uint8_t*)&g2v;
        const uint32_t aux32 = gas[0] | (gas[1] << 16);
        d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.5f;
        const uint8_t signs = tb.ks[(aux32 >> 7 * il) & 127];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            q[e] = (signs >> e) & 1 ? -(int)grid1[e] : (int)grid1[e];
            q[e + 4] = (signs >> (e + 4)) & 1 ? -(int)grid2[e] : (int)grid2[e];
        }
    } else if constexpr (T == T_IQ3_S) {
        const block_iq3_s* x = (const block_iq3_s*)row + sb;
        const uint8_t* qs = x->qs + 8 * ib;
        const uint32_t g1v = tb.g[qs[2 * il + 0] | ((x->qh[ib] << (8 - 2 * il)) & 256)];
        const uint32_t g2v = tb.g[qs[2 * il + 1] | ((x->qh[ib] << (7 - 2 * il)) & 256)];
        const uint8_t* grid1 = (const uint8_t*)&g1v;
        const uint8_t* grid2 = (const uint8_t*)&g2v;
        d = (float)x->d * (1 + 2 * ((x->scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
        const uint8_t signs = x->signs[4 * ib + il];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            q[e] = (signs >> e) & 1 ? -(int)grid1[e] : (int)grid1[e];
            q[e + 4] = (signs >> (e + 4)) & 1 ? -(int)grid2[e] : (int)grid2[e];
        }
    } else if constexpr (T == T_I3L || T == T_I3L8) {  // as i3l_dq8: the same d and grid values, signs as integers
        constexpr int L = T == T_I3L ? 32 : 8;
        const int i = sb * 4 + j / 8, c = i / L, l = i % L, j8 = j % 8;
        const uint8_t* base = row + (size_t)c * (55 * L / 2);
        const uint32_t* wv = (const uint32_t*)base;
        // the two 9-bit indices of groups 2 j8, 2 j8 + 1 sit at bits 18 j8 .. 18 j8 + 17 of the 144-bit stream
        // (words 0-3, then the u16 tail): two words, no dynamically indexed array
        const int b0 = 18 * j8, wd = b0 >> 5, sh = b0 & 31;
        const uint32_t tail = __ldg((const uint16_t*)(base + 24 * L) + l);  // read-only path: the slice is reused by 4 k-slices
        const uint32_t lo = wd < 4 ? __ldg(wv + wd * L + l) : tail;
        const uint32_t hi = wd + 1 < 4 ? __ldg(wv + (wd + 1) * L + l) : (wd + 1 == 4 ? tail : 0u);
        const uint32_t v = __funnelshift_r(lo, hi, sh);
        const uint32_t sg = __ldg(wv + (j8 < 4 ? 4 : 5) * L + l);
        const uint32_t scb = __ldg(base + 26 * L + l);
        d = __half2float(__ldg((const __half*)(base + 27 * L) + l / 4)) * (1 + 2 * ((scb >> (4 * (j8 / 4))) & 0xf));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = 2 * j8 + h;
            const uint32_t gv = tb.g[(v >> (9 * h)) & 511];
            const uint32_t m = sg << (t % 8);  // sign of value 4t+k now at bit 8k+7
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int gq = (int)((gv >> (8 * k)) & 0xff), sn = -(int)((m >> (8 * k + 7)) & 1);
                q[4 * h + k] = (gq ^ sn) - sn;
            }
        }
    } else if constexpr (d2_type<T>()) {
        D2Raw r;
        d2_load<T, false>(row, 4 * sb + j / 8, r);
        d = d2_scale<T>(r, (j % 8) / 2);
        uint32_t g[2], s;
        d2_group<T>(r, j % 8, tb.g, tb.ks, g[0], g[1], s);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int a = (int)((g[e / 4] >> (8 * (e % 4))) & 255);
            q[e] = (s >> e) & 1 ? -a : a;
        }
    } else if constexpr (T == T_IQ1_M) {
        const block_iq1_m* x = (const block_iq1_m*)row + sb;
        const uint16_t* sc = (const uint16_t*)x->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        const int ib16 = 2 * ib + il / 2;
        d = (float)scale.f16 * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1) * 0.125f;  // exact (power of two)
        const int delta8 = x->qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -9 : -7;  // 8 * (-1 -+ IQ1M_DELTA)
        uint32_t grid32[2];
        const int8_t* g = (const int8_t*)grid32;
        grid32[0] = tb.g[x->qs[4 * ib + il] | (((x->qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
        grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
        grid32[0] &= 0x0f0f0f0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) q[e] = (int)(8 * g[e] + delta8);
    }
}

}  // namespace solo
