// Project Neo: k-paired half2 prompt GEMM (SOLO_GEMM_N, default on; =0 is the round-4 k_gemmH). Included by gemm.cu.
//
// Same fp16 quantities as k_gemmH (gemmh.cuh): weights d * q - m with q an exact fp16 integer (|q| <= 128),
// activations scaled per (row, 256-value block) by a power of two into [8, 16). What differs is the grouping of the
// fp16 partial sums:
// - A half2 accumulator holds ONE output (row, token): its low half sums the products of the even k, its high half
//   those of the odd k ("k pairs": weights and activations are both stored k-contiguous, so one 32-bit shared word
//   is (k, k+1) for a row or a token, and HFMA2 multiplies pairs without any broadcast).
// - Each half takes at most 16 products: flush every 32 k for the types whose scales cover 32 values, every 16 k for
//   the per-16-scale types (8 products). Bound: 16 * 128 * 16 = 32768 < 65504, as before.
// - Flush: lo + hi in fp32 (both halves converted exactly), then t += d * (lo + hi) in fp32; per 256-value block
//   acc += d 2^-s (lo + hi) (fp32). Mins: t -= m * (sum of the 32 scaled fp32 activations of the block).
// Weights are built as fp16 integers without int->half conversions: (1536 + q) has the fp16 bit pattern 0x6600 + q
// for |q| <= 512, so a pair is one integer add away from its bits and one HSUB2 (exact) away from (q0, q1).
#pragma once
#include <cuda_fp16.h>
#include <type_traits>

namespace solo {

// test switch (bench_gh GH_DBG): bit 0 = skip the weight dequant (constant weights), bit 1 = skip the multiply-adds,
// bit 2 = all lanes of a warp load the same row, bit 3 = no weight loads, bit 4 = no activation loads
static __device__ int g_gn_dbg = 0;

template <int T> __host__ __device__ constexpr int gn_flush() {
    return (T == T_Q6_K || T == T_Q6L || T == T_IQ2_XS || T == T_IQ2_S || T == T_IQ1_M || T == T_2XSL || T == T_2SL) ? 16 : 32;
}

__device__ __forceinline__ uint32_t gn_pair(int a, int b) {  // fp16 (a, b), exact for |a|, |b| <= 512
    const uint32_t u = (uint32_t)a + ((uint32_t)b << 16) + 0x66006600u;
    const half2 h = __hsub2(*(const half2*)&u, __halves2half2(__ushort_as_half(0x6600), __ushort_as_half(0x6600)));
    return *(const uint32_t*)&h;
}

// 8 values [256 sb + 8 j, +8) of a row as fp16 integers (k order), with d and m as in dqi
template <int T>
__device__ __forceinline__ uint4 dqh(const uint8_t* __restrict__ row, int sb, int j, float& d, float& m,
                                     const QTab& tb) {
    int q[8];
    dqi<T>(row, sb, j, q, d, m, tb);
    return make_uint4(gn_pair(q[0], q[1]), gn_pair(q[2], q[3]), gn_pair(q[4], q[5]), gn_pair(q[6], q[7]));
}

// I3L / I3L8 (i3l.cuh layout): one grid group (4 values) of a 64-value slice as two fp16 pairs. gv = the grid
// word (4 unsigned bytes), m = the slice's sign word shifted so the sign of value k sits at bit 8 k + 7.
// |g| pair: bytes (g, 0x66) are the fp16 bits of 1536 + g, HSUB2 1536 is exact; the sign is the fp16 sign bit.
__device__ __forceinline__ void gn_i3_group(uint32_t gv, uint32_t m, uint32_t& p0, uint32_t& p1) {
    const half2 c = __halves2half2(__ushort_as_half(0x6600), __ushort_as_half(0x6600));
    uint32_t a = __byte_perm(gv, 0x66666666u, 0x5150), b = __byte_perm(gv, 0x66666666u, 0x5352);
    half2 ha = __hsub2(*(const half2*)&a, c), hb = __hsub2(*(const half2*)&b, c);
    a = *(const uint32_t*)&ha;
    b = *(const uint32_t*)&hb;
    p0 = a ^ (__byte_perm(m, 0u, 0x1404) & 0x80008000u);
    p1 = b ^ (__byte_perm(m, 0u, 0x3424) & 0x80008000u);
}


// fp16 pair (a, b) from a word holding a in bits [0, 16) and b in [16, 32) as unsigned integers <= 511
__device__ __forceinline__ uint32_t gn_upair(uint32_t u) {
    u += 0x66006600u;
    const half2 h = __hsub2(*(const half2*)&u, __halves2half2(__ushort_as_half(0x6600), __ushort_as_half(0x6600)));
    return *(const uint32_t*)&h;
}
// 16 5-bit fields at bit SH + 5 e of the 96-bit (w0, w1, w2), as 8 unsigned pairs (field 2p in the low half)
template <int SH>
__device__ __forceinline__ void gn_f5x16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t (&u)[8]) {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        constexpr int dummy = 0;
        const int b = SH + 10 * p + dummy;
        const uint32_t x = b < 32 ? __funnelshift_r(w0, w1, b & 31) : b < 64 ? __funnelshift_r(w1, w2, b & 31) : (w2 >> (b & 31));
        u[p] = (x & 31u) | ((x & 0x3e0u) << 11);
    }
}
// 16 6-bit fields at bit 6 e of (w0, w1, w2)
__device__ __forceinline__ void gn_f6x16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t (&u)[8]) {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int b = 12 * p;
        const uint32_t x = b < 32 ? __funnelshift_r(w0, w1, b & 31) : b < 64 ? __funnelshift_r(w1, w2, b & 31) : (w2 >> (b & 31));
        u[p] = (x & 63u) | ((x & 0xfc0u) << 10);
    }
}
// 8 nibbles of a word (value e at bit 4 e) as 4 unsigned pairs
__device__ __forceinline__ void gn_f4x8(uint32_t w, uint32_t* u) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t x = w >> (8 * p);
        u[p] = (x & 15u) | ((x & 0xf0u) << 12);
    }
}
// 8 signed bytes of (w0, w1) as 4 fp16 pairs: (b ^ 0x80) | 0x6600 = bits of 1664 + q, HSUB2 1664 (exact)
__device__ __forceinline__ void gn_s8x8(uint32_t w0, uint32_t w1, uint32_t* o) {
    const half2 c = __halves2half2(__ushort_as_half(0x6680), __ushort_as_half(0x6680));
    const uint32_t a[4] = {__byte_perm(w0, 0u, 0x4140), __byte_perm(w0, 0u, 0x4342), __byte_perm(w1, 0u, 0x4140),
                           __byte_perm(w1, 0u, 0x4342)};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t u = a[p] ^ 0x66806680u;
        const half2 h = __hsub2(*(const half2*)&u, c);
        o[p] = *(const uint32_t*)&h;
    }
}


// sign byte (bit e = sign of value e) -> two words with the sign of value e at bit 8 (e % 4) + 7
__device__ __forceinline__ uint32_t gn_sspread(uint32_t s4) { return s4 * 0x10204080u; }  // s4 < 16, no carries

// 8 values of an IQ2/IQ3_XXS group as 4 fp16 pairs: grid bytes (unsigned) g0..g7, sign byte s; same q as dqi
__device__ __forceinline__ uint4 gn_grid8(uint32_t g0, uint32_t g1, uint32_t s) {
    uint32_t o[4];
    gn_i3_group(g0, gn_sspread(s & 15), o[0], o[1]);
    gn_i3_group(g1, gn_sspread(s >> 4), o[2], o[3]);
    return make_uint4(o[0], o[1], o[2], o[3]);
}
// IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS: values [256 sb + 8 j, +8) as fp16 pairs, d as dqi
template <int T>
__device__ __forceinline__ uint4 dq8h(const uint8_t* __restrict__ row, int sb, int j, float& d, const QTab& tb) {
    const int il = j % 4, ib = j / 4;
    if constexpr (T == T_IQ2_XXS) {
        const block_iq2_xxs* x = (const block_iq2_xxs*)row + sb;
        const uint16_t* q2 = x->qs + 4 * ib;
        const uint2 gv = ((const uint2*)tb.g)[((const uint8_t*)q2)[il]];
        const uint32_t aux32 = q2[2] | (q2[3] << 16);
        d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.25f;
        return gn_grid8(gv.x, gv.y, tb.ks[(aux32 >> 7 * il) & 127]);
    } else if constexpr (T == T_IQ2_XS) {
        const block_iq2_xs* x = (const block_iq2_xs*)row + sb;
        const uint16_t qv = x->qs[4 * ib + il];
        const uint2 gv = ((const uint2*)tb.g)[qv & 511];
        d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        return gn_grid8(gv.x, gv.y, tb.ks[qv >> 9]);
    } else if constexpr (T == T_IQ2_S) {
        const block_iq2_s* x = (const block_iq2_s*)row + sb;
        const uint2 gv = ((const uint2*)tb.g)[x->qs[4 * ib + il] | ((x->qh[ib] << (8 - 2 * il)) & 0x300)];
        d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        return gn_grid8(gv.x, gv.y, x->qs[QK_K / 8 + 4 * ib + il]);
    } else {  // IQ3_XXS
        const block_iq3_xxs* x = (const block_iq3_xxs*)row + sb;
        const uint8_t* q3 = x->qs + 8 * ib;
        const uint16_t* gas = (const uint16_t*)(x->qs + QK_K / 4) + 2 * ib;
        const uint32_t aux32 = gas[0] | (gas[1] << 16);
        d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.5f;
        return gn_grid8(tb.g[q3[2 * il + 0]], tb.g[q3[2 * il + 1]], tb.ks[(aux32 >> 7 * il) & 127]);
    }
}

// 16 values [k, k + 16) of a row (k a multiple of 16), in two phases so the global loads of the next stage are in
// flight during the current stage's multiply-adds: dql<T> issues the loads into a GnRaw, dqd<T> decodes them into
// fp16 integer pairs (k order), d for both groups of 8 (the scale granularity is 16 values at least) and m (K-quant
// min). Same d, m and values as dqi (bench_gh checks every value). Types without a split: all work in dqd.
struct GnRaw {
    uint32_t a, b, c, d, e, f, g, h;
};
template <int T>
__device__ __forceinline__ void dql(const uint8_t* __restrict__ row, int k, GnRaw& r) {
    if constexpr (T == T_I3L || T == T_I3L8) {
        constexpr int L = T == T_I3L ? 32 : 8;
        const int i = k >> 6, c = i / L, l = i % L, a = (k >> 3) & 7;  // a in {0, 2, 4, 6}: groups 2a .. 2a + 3
        const uint8_t* base = row + c * (55 * L / 2);
        const uint32_t* wv = (const uint32_t*)base;
        const int wd = a * 18 >> 5;  // 0..3
        r.a = __ldg(wv + wd * L + l);
        r.b = wd < 3 ? __ldg(wv + (wd + 1) * L + l) : (uint32_t)__ldg((const uint16_t*)(base + 24 * L) + l);
        r.c = __ldg(wv + (a < 4 ? 4 : 5) * L + l);
        r.d = __ldg(base + 26 * L + l);
        r.e = __ldg((const uint16_t*)(base + 27 * L) + l / 4);
    } else if constexpr (T == T_Q5L || T == T_Q4L || T == T_Q6L || T == T_I4L) {
        const int i = k >> 6, l = i & 31, g8 = (k >> 3) & 7;  // g8 even: values 8 g8 .. 8 g8 + 15 of slice l
        const uint8_t* base = row + (i >> 5) * ls_chunk_bytes<T>();
        const uint32_t* wv = (const uint32_t*)base;
        if constexpr (T == T_Q5L || T == T_Q6L) {
            const int w0 = T == T_Q5L ? (5 * g8) >> 2 : 3 * (g8 >> 1);
            r.a = ls_wldg<T>(base, l, w0);
            r.b = ls_wldg<T>(base, l, w0 + 1);
            r.c = ls_wldg<T>(base, l, w0 + 2);
        } else {
            r.a = ls_wldg<T>(base, l, g8);
            r.b = ls_wldg<T>(base, l, g8 + 1);
        }
        if constexpr (T == T_Q4L || T == T_Q5L) {
            const uint32_t* dbase = (const uint32_t*)(base + ls_dreg_off<T>());
            r.d = __ldg(dbase + l);
            const uint4 dv = __ldg((const uint4*)(dbase + (l & ~3)));
            r.e = dv.x, r.f = dv.y, r.g = dv.z, r.h = dv.w;
        } else if constexpr (T == T_Q6L) {
            r.d = ls_wldg<T>(base, l, 12);
            r.e = __ldg((const uint16_t*)(base + 13 * 128) + l / 4);
        } else {
            const uint16_t* aux = (const uint16_t*)(base + 8 * 128);
            const uint2 a4 = __ldg((const uint2*)(aux + (l & ~3)));
            r.c = __ldg(aux + l);
            r.e = a4.x, r.f = a4.y;
        }
    } else if constexpr (T == T_Q8L) {
        const uint8_t* b = row + (k >> 8) * 272;
        const int j = (k & 255) >> 3;
        const uint4 w = __ldg((const uint4*)(b + 8 * j));
        r.a = w.x, r.b = w.y, r.c = w.z, r.d = w.w;
        r.e = __ldg((const uint16_t*)(b + 256) + j / 4);
    } else if constexpr (T == T_IQ2_XXS) {
        const block_iq2_xxs* x = (const block_iq2_xxs*)row + (k >> 8);
        const int ib = (k & 255) >> 5;
        const uint16_t* q2 = x->qs + 4 * ib;
        r.a = __ldg(q2) | ((uint32_t)__ldg(q2 + 1) << 16);
        r.b = __ldg(q2 + 2) | ((uint32_t)__ldg(q2 + 3) << 16);
        r.c = __ldg((const uint16_t*)&x->d);
    } else if constexpr (T == T_IQ2_XS) {
        const block_iq2_xs* x = (const block_iq2_xs*)row + (k >> 8);
        const int j = (k & 255) >> 3, ib = j / 4, il = j % 4;
        r.a = __ldg(x->qs + 4 * ib + il);
        r.b = __ldg(x->qs + 4 * ib + il + 1);
        r.c = __ldg(x->scales + ib);
        r.d = __ldg((const uint16_t*)&x->d);
    } else if constexpr (T == T_IQ2_S) {
        const block_iq2_s* x = (const block_iq2_s*)row + (k >> 8);
        const int j = (k & 255) >> 3, ib = j / 4, il = j % 4;
        r.a = __ldg(x->qs + 4 * ib + il) | ((uint32_t)__ldg(x->qs + 4 * ib + il + 1) << 8);
        r.b = __ldg(x->qh + ib);
        r.c = __ldg(x->scales + ib);
        r.d = __ldg(x->qs + QK_K / 8 + 4 * ib + il) | ((uint32_t)__ldg(x->qs + QK_K / 8 + 4 * ib + il + 1) << 8);
        r.e = __ldg((const uint16_t*)&x->d);
    } else if constexpr (d2_type<T>()) {
        D2Raw s;
        d2_load<T, false>(row, k >> 6, s);
        r.a = s.w[0], r.b = s.w[1], r.c = s.w[2], r.d = s.w[3], r.h = s.d;
        if constexpr (d2_words<T>() >= 5) r.e = s.w[4];
        if constexpr (d2_words<T>() >= 6) r.f = s.w[5];
        if constexpr (T == T_2XSL) r.g = s.sc;
    } else if constexpr (T == T_IQ3_XXS) {
        const block_iq3_xxs* x = (const block_iq3_xxs*)row + (k >> 8);
        const int j = (k & 255) >> 3, ib = j / 4, il = j % 4;
        const uint16_t* q3 = (const uint16_t*)(x->qs + 8 * ib + 2 * il);
        const uint16_t* gas = (const uint16_t*)(x->qs + QK_K / 4) + 2 * ib;
        r.a = __ldg(q3) | ((uint32_t)__ldg(q3 + 1) << 16);
        r.b = __ldg(gas) | ((uint32_t)__ldg(gas + 1) << 16);
        r.c = __ldg((const uint16_t*)&x->d);
    }
}
__device__ __forceinline__ float gn_h(uint32_t bits) { return __half2float(__ushort_as_half((unsigned short)bits)); }

template <int T>
__device__ __forceinline__ void dqd(const uint8_t* __restrict__ row, int k, const GnRaw& r, uint4& v0, uint4& v1,
                                    float& d, float& m, const QTab& tb, const uint32_t* __restrict__ xt) {
    m = 0.f;
    if constexpr (T == T_I3L || T == T_I3L8) {
        const int a = (k >> 3) & 7;
        d = gn_h(r.e) * (1 + 2 * ((r.d >> (4 * (a / 4))) & 0xf));
        const int sh = (a * 18) & 31;  // <= 12
        const uint32_t v = __funnelshift_r(r.a, r.b, sh), v2 = __funnelshift_r(r.a, r.b, sh + 18);  // indices 0-1, 2-3
        const int t8 = (2 * a) & 7;  // t % 8 of the first group (the sign word holds 8 groups)
        uint32_t p[8];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t gv = tb.g[((h < 2 ? v : v2) >> (9 * (h & 1))) & 511];
            gn_i3_group(gv, r.c << (t8 + h), p[2 * h], p[2 * h + 1]);
        }
        v0 = make_uint4(p[0], p[1], p[2], p[3]);
        v1 = make_uint4(p[4], p[5], p[6], p[7]);
    } else if constexpr (T == T_Q5L || T == T_Q4L || T == T_Q6L || T == T_I4L) {
        const int l = (k >> 6) & 31, g8 = (k >> 3) & 7;
        uint32_t u[8];
        if constexpr (T == T_Q5L) {
            if (g8 & 2) gn_f5x16<16>(r.a, r.b, r.c, u);
            else gn_f5x16<0>(r.a, r.b, r.c, u);
        } else if constexpr (T == T_Q6L) {
            gn_f6x16(r.a, r.b, r.c, u);
#pragma unroll
            for (int p = 0; p < 8; ++p) u[p] -= 0x00200020u;  // q - 32 per half (the +1536 below keeps both positive)
        } else {
            gn_f4x8(r.a, u);
            gn_f4x8(r.b, u + 4);
        }
        if constexpr (T == T_Q4L || T == T_Q5L) {
            const uint32_t dd = (r.e >> 24) | ((r.f >> 24) << 8) | ((r.g >> 24) << 16) | ((r.h >> 24) << 24);
            const half2 dm = *(const half2*)&dd;
            const int h = g8 / 4;
            d = __low2float(dm) * (uint8_t)((r.d >> (12 * h)) & 63);
            m = __high2float(dm) * (uint8_t)((r.d >> (12 * h + 6)) & 63);
        } else if constexpr (T == T_Q6L) {
            d = gn_h(r.e) * (int8_t)(r.d >> (8 * (g8 / 2)));
        } else {  // I4L: table values through the byte -> fp16 pair table
            const uint32_t dbits = ((r.e >> 12) & 0xF) | ((r.e >> 28) << 4) | (((r.f >> 12) & 0xF) << 8) | ((r.f >> 28) << 12);
            const int sc = (r.c >> (6 * (g8 / 4))) & 63;
            d = gn_h(dbits) * (sc - 32);
#pragma unroll
            for (int p = 0; p < 8; ++p) u[p] = xt[(u[p] & 15) | ((u[p] >> 12) & 0xf0)];
            v0 = make_uint4(u[0], u[1], u[2], u[3]);
            v1 = make_uint4(u[4], u[5], u[6], u[7]);
            return;
        }
        (void)l;
        v0 = make_uint4(gn_upair(u[0]), gn_upair(u[1]), gn_upair(u[2]), gn_upair(u[3]));
        v1 = make_uint4(gn_upair(u[4]), gn_upair(u[5]), gn_upair(u[6]), gn_upair(u[7]));
    } else if constexpr (T == T_Q8L) {
        d = gn_h(r.e);
        uint32_t o[8];
        gn_s8x8(r.a, r.b, o);
        gn_s8x8(r.c, r.d, o + 4);
        v0 = make_uint4(o[0], o[1], o[2], o[3]);
        v1 = make_uint4(o[4], o[5], o[6], o[7]);
    } else if constexpr (T == T_IQ2_XXS) {
        const int il = ((k & 255) >> 3) % 4;  // even
        const uint2* g = (const uint2*)tb.g;
        d = gn_h(r.c) * (0.5f + (r.b >> 28)) * 0.25f;
        const uint2 g0 = g[(r.a >> (8 * il)) & 255], g1 = g[(r.a >> (8 * il + 8)) & 255];
        v0 = gn_grid8(g0.x, g0.y, tb.ks[(r.b >> 7 * il) & 127]);
        v1 = gn_grid8(g1.x, g1.y, tb.ks[(r.b >> 7 * (il + 1)) & 127]);
    } else if constexpr (T == T_IQ2_XS) {
        const int il = ((k & 255) >> 3) % 4;
        const uint2* g = (const uint2*)tb.g;
        d = gn_h(r.d) * (0.5f + ((r.c >> 4 * (il / 2)) & 0xf)) * 0.25f;
        const uint2 g0 = g[r.a & 511], g1 = g[r.b & 511];
        v0 = gn_grid8(g0.x, g0.y, tb.ks[r.a >> 9]);
        v1 = gn_grid8(g1.x, g1.y, tb.ks[r.b >> 9]);
    } else if constexpr (T == T_IQ2_S) {
        const int il = ((k & 255) >> 3) % 4;
        const uint2* g = (const uint2*)tb.g;
        d = gn_h(r.e) * (0.5f + ((r.c >> 4 * (il / 2)) & 0xf)) * 0.25f;
        const uint2 g0 = g[(r.a & 255) | ((r.b << (8 - 2 * il)) & 0x300)];
        const uint2 g1 = g[((r.a >> 8) & 255) | ((r.b << (6 - 2 * il)) & 0x300)];
        v0 = gn_grid8(g0.x, g0.y, r.d & 255);
        v1 = gn_grid8(g1.x, g1.y, (r.d >> 8) & 255);
    } else if constexpr (d2_type<T>()) {
        D2Raw s;
        s.w[0] = r.a, s.w[1] = r.b, s.w[2] = r.c, s.w[3] = r.d, s.w[4] = r.e, s.w[5] = r.f, s.sc = r.g, s.d = r.h;
        const int t = (k >> 3) & 7;  // even
        d = d2_scale<T>(s, t / 2);
        uint32_t g0, g1, sg;
        d2_group<T>(s, t, tb.g, tb.ks, g0, g1, sg);
        v0 = gn_grid8(g0, g1, sg);
        d2_group<T>(s, t + 1, tb.g, tb.ks, g0, g1, sg);
        v1 = gn_grid8(g0, g1, sg);
    } else if constexpr (T == T_IQ3_XXS) {
        const int il = ((k & 255) >> 3) % 4;
        d = gn_h(r.c) * (0.5f + (r.b >> 28)) * 0.5f;
        v0 = gn_grid8(tb.g[r.a & 255], tb.g[(r.a >> 8) & 255], tb.ks[(r.b >> 7 * il) & 127]);
        v1 = gn_grid8(tb.g[(r.a >> 16) & 255], tb.g[r.a >> 24], tb.ks[(r.b >> 7 * (il + 1)) & 127]);
    } else {
        float d1, m1;
        v0 = dqh<T>(row, k / 256, (k % 256) / 8, d, m, tb);
        v1 = dqh<T>(row, k / 256, (k % 256) / 8 + 1, d1, m1, tb);
    }
}
template <int T>
__device__ __forceinline__ void dqs(const uint8_t* __restrict__ row, int k, uint4& v0, uint4& v1, float& d, float& m,
                                    const QTab& tb, const uint32_t* __restrict__ xt) {
    GnRaw r;
    dql<T>(row, k, r);
    dqd<T>(row, k, r, v0, v1, d, m, tb, xt);
}

__device__ __forceinline__ half2 gn_h2(const uint4& v, int p) {
    const uint32_t u = p == 0 ? v.x : p == 1 ? v.y : p == 2 ? v.z : v.w;
    return *(const half2*)&u;
}

// one 8-k step (4 k pairs) of the register tile; FIRST: the step opens a flush period (multiply instead of add).
// The activations of the step are loaded once, the weights one row at a time (fewer live registers).
template <bool FIRST, int RTE, int RME, int RM, int RT, int NTX, int NTY, int SP>
__device__ __forceinline__ void gn_step(const __half (*__restrict__ Wb)[SP], const __half (*__restrict__ Xb)[SP], int kk,
                                        int ty, int tx, half2 (&ah)[RM][RT]) {
    uint4 xq[RTE];
#pragma unroll
    for (int j = 0; j < RTE; ++j) xq[j] = *(const uint4*)&Xb[tx + NTX * j][kk];
#pragma unroll
    for (int i = 0; i < RME; ++i) {
        const uint4 wq = *(const uint4*)&Wb[ty + NTY * i][kk];
#pragma unroll
        for (int p = 0; p < 4; ++p)
#pragma unroll
            for (int j = 0; j < RTE; ++j) {
                const half2 w = gn_h2(wq, p), x = gn_h2(xq[j], p);
                ah[i][j] = (FIRST && p == 0) ? __hmul2(w, x) : __hfma2(w, x, ah[i][j]);
            }
    }
}

// Tile BM rows x BT tokens, stage of BK k (BM * BK = 4096: one 16-value weight unit per thread). Thread (ty, tx)
// owns rows ty + NTY i and tokens tx + NTX j. BK = 16 (experts, BM = 256): a 32-k flush period spans two stages
// (the fp16 partials carry across the stage boundary; same grouping as BK = 32).
// NTH = 512 (BT = 64 with 4x4 register tiles): threads 0-255 stage the weights, 256-511 the activations (warp-uniform
// roles), all 512 multiply; one block per SM (16 warps, as two 256-thread blocks).
template <int T, int BM, int BT, int BK, int RM, int RT, int NTH = 256>
__global__ void __launch_bounds__(NTH, NTH == 512 ? 1 : (RM * RT >= 16 && BM == 128) ? 2 : 1) k_gemmN(const uint8_t* __restrict__ W, size_t rb, size_t eb, int K, int M,
                                                const __half* __restrict__ Xh, const float* __restrict__ sinv,
                                                const float* __restrict__ xs16, const int* __restrict__ xrow,
                                                float* __restrict__ Y, int ldy, const int* __restrict__ yrow,
                                                const GTile* __restrict__ tiles, const int* __restrict__ ntiles,
                                                int mode, float* __restrict__ part, size_t pstride, int swapxy) {
    constexpr int SP = BK + 8;  // row stride 80 / 48 bytes: the 16-byte accesses of 8 lanes hit distinct banks
    constexpr int NTX = BT / RT, NTY = BM / RM, XU = BK / 8;  // XU: 8-value activation units per token
    constexpr int WU = BM * BK / 16;  // 16-value weight units per stage
    static_assert(NTX * NTY == NTH, "thread count");
    static_assert(WU == 256, "one weight unit per staging thread");
    static_assert(BT * XU <= 256, "one uint4 of activations per thread per stage");
    constexpr bool SPLIT = NTH >= WU + BT * XU;  // separate weight and activation staging threads
    constexpr bool MIN = gh_min<T>();
    static_assert(!MIN || BK == 32, "K-quant mins per 32 values need 32-k stages");
    constexpr int FL = gn_flush<T>();
    constexpr int NH = BK / 16;  // scale groups (16 values) per stage
    // swapxy (dense): consecutive blocks take the token tiles of one row tile, so its weights are reused from L2
    const int tix = swapxy ? blockIdx.x : blockIdx.y;
    if (tix >= *ntiles) return;
    const GTile tl = tiles[tix];
    const int m0 = (swapxy ? blockIdx.y : blockIdx.x) * BM;
    // two stage buffers, or one for the types with large tables (IQ2_XS/IQ2_S/IQ1_M grids) so 2 blocks fit an SM
    constexpr int NB = qtab_words<T>() > 1024 ? 1 : 2;
    __shared__ __align__(16) __half Ws[NB][BM][SP];
    __shared__ __align__(16) __half Xs[NB][BT][SP];
    __shared__ float Ds[NB][NH][BM];
    __shared__ float Ms[MIN ? NB : 1][MIN ? BM : 1];
    __shared__ float Ss[NB][BT], Xm[MIN ? NB : 1][MIN ? BT : 1];
    __shared__ int xr[BT];
    __shared__ __align__(16) uint32_t tabs[qtab_words<T>() > 0 ? qtab_words<T>() : 1];
    const QTab tb = qtab_load<T>(tabs);
    const int tid = threadIdx.x;
    __shared__ uint32_t i4t[T == T_I4L ? 256 : 1];  // I4L: byte (two table indices) -> fp16 pair of table values
    if constexpr (T == T_I4L)
        if (tid < 256) i4t[tid] = gn_pair(kvalues_iq4nl[tid & 15], kvalues_iq4nl[tid >> 4]);
    if (tid < BT) {
        const int i = tl.start + tid;
        xr[tid] = tid < tl.cnt ? (xrow ? xrow[i] : i) : -1;
    }
    const int tx = tid % NTX, ty = tid / NTX;
    const int dbg = g_gn_dbg;
    half2 ah[RM][RT];
    // fp32 output sums; the flush adds (d 2^-s) (lo + hi) directly (2^-s is a power of two, so d 2^-s is exact
    // for every non-pathological block scale)
    float acc[RM][RT];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RT; ++j) {
            acc[i][j] = 0.f;
            ah[i][j] = __float2half2_rn(0.f);
        }
    __syncthreads();
    // staging roles: weights = one row, 16 k (two groups of 8); activations = one token, 8 k
    const bool isw = !SPLIT || tid < WU;
    const int wrow = tid % BM, wh = isw ? tid / BM : 0;
    const bool wok = m0 + wrow < M;
    const uint8_t* wr = W + (size_t)tl.e * eb + (size_t)(wok ? m0 + ((dbg & 4) ? (wrow & ~31) : wrow) : 0) * rb;
    const int xt = SPLIT ? (tid >= NTH - BT * XU ? tid - (NTH - BT * XU) : 0) : tid;
    const int xtok = xt / XU, xp = xt % XU;
    const bool xact = SPLIT ? tid >= NTH - BT * XU : tid < BT * XU;
    const int xrr = xact ? xr[xtok] : -1;  // tid >= BT * XU: no activation slot (xr not read)
    uint4 wv0, wv1, xv;
    GnRaw raw;
    // xsm + xsm1 at the commit (not at the load: the add would wait for the loads before the stage's multiply-adds)
    float wd = 0.f, wm = 0.f, xsi = 0.f, xsm = 0.f, xsm1 = 0.f;
    // Global loads without branches: a load issued inside a divergent region makes the compiler wait for it at the
    // reconvergence point, i.e. before this stage's multiply-adds. Rows past M and empty token slots load row 0
    // (valid memory); their values are dropped at the decode / commit.
    const __half* xsl = Xh + (size_t)(xrr >= 0 ? xrr : 0) * K + xp * 8;
    const float* sil = sinv + (size_t)(xrr >= 0 ? xrr : 0) * (K / 256);
    const float* sml = xs16 + (size_t)(xrr >= 0 ? xrr : 0) * (K / 16);
    auto load = [&](int k0) {  // global loads of stage k0 (weights raw, activations)
        if (isw && !(dbg & 8)) dql<T>(wr, k0 + 16 * wh, raw);
        if ((!SPLIT || xact) && !(dbg & 16)) xv = *(const uint4*)(xsl + k0);
        xsi = sil[k0 / 256];
        if constexpr (MIN) xsm = sml[k0 / 16], xsm1 = sml[k0 / 16 + 1];
    };
    auto decode = [&](int k0) {
        if (!isw) {
        } else if (wok && !(dbg & 1)) {
            dqd<T>(wr, k0 + 16 * wh, raw, wv0, wv1, wd, wm, tb, i4t);
        } else if (wok) {
            wv0 = wv1 = make_uint4(0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u);
            wd = 1.f;
            wm = 0.f;
        } else {
            wv0 = wv1 = make_uint4(0, 0, 0, 0);
            wd = wm = 0.f;
        }
    };
    auto commit = [&](int b) {
        if (isw) {
            *(uint4*)&Ws[b][wrow][16 * wh] = wv0;
            *(uint4*)&Ws[b][wrow][16 * wh + 8] = wv1;
            Ds[b][wh][wrow] = wd;
            if constexpr (MIN)
                if (wh == 0) Ms[b][wrow] = wm;
        }
        if (xact) {
            *(uint4*)&Xs[b][xtok][8 * xp] = xrr >= 0 ? xv : make_uint4(0, 0, 0, 0);
            if (xp == 0) {
                Ss[b][xtok] = xrr >= 0 ? xsi : 0.f;
                if constexpr (MIN) Xm[b][xtok] = xrr >= 0 ? xsm + xsm1 : 0.f;
            }
        }
    };
    const int kb = (int)((long)K / 32 * blockIdx.z / gridDim.z) * 32, ke = (int)((long)K / 32 * (blockIdx.z + 1) / gridDim.z) * 32;
    load(kb);
    decode(kb);
    commit(0);
    __syncthreads();
    int b = 0;
    // a 32-k flush period = 32 / BK stages (PH = the stage's phase in it, compile time)
    for (int k0 = kb; k0 < ke; k0 += 32) {
#pragma unroll
        for (int PH = 0; PH < 32 / BK; ++PH) {
            const int ks = k0 + PH * BK;
            const bool more = ks + BK < ke;
            if (more) load(ks + BK);
            float si[RT];
#pragma unroll
            for (int j = 0; j < RT; ++j) si[j] = Ss[b][tx + NTX * j];
            // the stage's steps of 8 k (g = index of the step in the 32-k period), flushes; RTE = token columns
            // computed: the columns that hold tokens (token tx + NTX j; the tile holds tl.cnt), 1 to RT; the other columns are
            // empty for every thread of the block
            auto stage = [&](auto rte, auto rme) {
                constexpr int RTE = decltype(rte)::value, RME = decltype(rme)::value;
                auto flush = [&](int h) {  // each half holds FL / 2 <= 16 products
#pragma unroll
                    for (int i = 0; i < RME; ++i) {
                        const float dr = Ds[b][h][ty + NTY * i];
#pragma unroll
                        for (int j = 0; j < RTE; ++j) {
                            const float f = __low2float(ah[i][j]) + __high2float(ah[i][j]);
                            acc[i][j] = fmaf(dr * si[j], f, acc[i][j]);
                        }
                    }
                };
#pragma unroll
                for (int st = 0; st < BK / 8; ++st) {
                    const int g = PH * (BK / 8) + st;  // compile time after unrolling
                    if (g == 0 || (FL == 16 && g == 2))
                        gn_step<true, RTE, RME, RM, RT, NTX, NTY, SP>(Ws[b], Xs[b], 8 * st, ty, tx, ah);
                    else
                        gn_step<false, RTE, RME, RM, RT, NTX, NTY, SP>(Ws[b], Xs[b], 8 * st, ty, tx, ah);
                    if ((FL == 16 && g == 1) || g == 3) flush(st / 2);
                }
            };
            if (!(dbg & 2)) {
                // and RME = 1 row group when the rows past M leave only rows ty < NTY (last tile of a short matrix)
                using RTh = std::integral_constant<int, (RT >= 2 ? RT / 2 : RT)>;
                using RTf = std::integral_constant<int, RT>;
                if (RM > 1 && M - m0 <= NTY) stage(RTf{}, std::integral_constant<int, 1>{});
                else if (RT == 4 && tl.cnt <= NTX) stage(std::integral_constant<int, 1>{}, std::integral_constant<int, RM>{});
                else if (RT >= 2 && tl.cnt <= BT / 2) stage(RTh{}, std::integral_constant<int, RM>{});
                else if (RT == 4 && tl.cnt <= 3 * NTX) stage(std::integral_constant<int, 3>{}, std::integral_constant<int, RM>{});
                else stage(RTf{}, std::integral_constant<int, RM>{});
            }
            if constexpr (MIN) {  // min term per 32-value block
#pragma unroll
                for (int i = 0; i < RM; ++i) {
                    const float mr = Ms[b][ty + NTY * i];
#pragma unroll
                    for (int j = 0; j < RT; ++j) acc[i][j] = fmaf(-(mr * si[j]), Xm[b][tx + NTX * j], acc[i][j]);
                }
            }
            if constexpr (NB == 2) {
                if (more) {
                    decode(ks + BK);
                    commit(b ^ 1);
                }
                __syncthreads();
                b ^= 1;
            } else {
                if (more) decode(ks + BK);
                __syncthreads();
                if (more) commit(0);
                __syncthreads();
            }
        }
    }
    // outputs through shared memory (the stage buffers, free now) so each warp stores consecutive rows of a token
    constexpr int SROW = BM + 1, CF = (NB * BM * SP / 2) / SROW, CT = CF >= 32 ? 32 : CF >= 16 ? 16 : 8;
    static_assert(CF >= 8, "output staging");
    float* S = (float*)&Ws[0][0][0];
    float* dst = gridDim.z > 1 ? part + (size_t)blockIdx.z * pstride : Y;
    const bool add = mode && gridDim.z == 1;
#pragma unroll
    for (int c = 0; c < (BT + CT - 1) / CT; ++c) {
#pragma unroll
        for (int j = 0; j < RT; ++j) {
            const int tok = tx + NTX * j - c * CT;
            if (tok >= 0 && tok < CT)
#pragma unroll
                for (int i = 0; i < RM; ++i) S[tok * SROW + ty + NTY * i] = acc[i][j];
        }
        __syncthreads();
        for (int idx = tid; idx < CT * BM; idx += NTH) {
            const int tk = c * CT + idx / BM, r = idx % BM;
            if (tk < tl.cnt && m0 + r < M) {
                const int yr = yrow ? yrow[tl.start + tk] : tl.start + tk;
                float* d = dst + (size_t)yr * ldy + m0 + r;
                const float v = S[(idx / BM) * SROW + r];
                *d = add ? *d + v : v;
            }
        }
        __syncthreads();
    }
}


}  // namespace solo
#include "gemml.cuh"
namespace solo {

// Launch: dense (xrow == yrow == nullptr) and expert tiles of bt tokens.
template <int T>
void gn_launch(const DW& W, const __half* xh, const float* xsinv, const float* xs16, const int* xrow, float* Y, int ldy,
               const int* yrow, const GTile* tiles, const int* ntiles, int max_tiles, int mode, int bt, cudaStream_t st,
               int ks, float* part, size_t pstride) {
    const int sw = xrow == nullptr && yrow == nullptr;  // dense: the token tiles of a row tile run together
    auto grid = [&](int bm) {
        const unsigned rt = (unsigned)((W.M + bm - 1) / bm);
        return dim3(sw ? (unsigned)max_tiles : rt, sw ? rt : (unsigned)max_tiles, (unsigned)ks);
    };
#define GN_ARGS W.d, W.row_bytes, W.expert_bytes(), (int)W.K, (int)W.M, xh, xsinv, xs16, xrow, Y, ldy, yrow, tiles, \
                ntiles, mode, part, pstride, sw
    static const int gl = env_int("SOLO_GN_L", 1);  // slice-owned weight staging (gemml.cuh)
    if constexpr (gl_type<T>())
        if (gl && bt >= 32 && W.K % 256 == 0 && (bt == 128 || (W.K / ks) % 128 == 0)) {  // k_gemmL cuts K at multiples of 128
            if constexpr (ls_type<T>() || T == T_Q8L)
                if (bt == 128) {
                    k_gemmL<T, 128><<<grid(128), 256, 0, st>>>(GN_ARGS);
                    return;
                }
            if constexpr (T != T_Q8L) {
                if (bt == 64) k_gemmL<T, 64><<<grid(128), 512, 0, st>>>(GN_ARGS);
                else k_gemmL<T, 32><<<grid(128), 256, 0, st>>>(GN_ARGS);
                return;
            }
        }
    if (bt == 64)
        k_gemmN<T, 128, 64, 32, 4, 4, 512><<<grid(128), 512, 0, st>>>(GN_ARGS);
    else if (bt == 32)
        k_gemmN<T, 128, 32, 32, 4, 4><<<grid(128), 256, 0, st>>>(GN_ARGS);
    else if (bt == 16)
        k_gemmN<T, 128, 16, 32, 4, 2><<<grid(128), 256, 0, st>>>(GN_ARGS);
    else
        throw std::runtime_error("prompt GEMM: tiles of 16, 32, 64 or (k_gemmL, lane-sliced dense types) 128 tokens");
#undef GN_ARGS
}

}  // namespace solo
