// Project Neo: lane-sliced (LS) weight layouts for the dense matrices, a lossless re-arrangement made at load time.
//
// A row is cut into slices of 64 consecutive values; 32 slices (2048 values) form a chunk, read by the 32 lanes of a
// warp, lane l taking slice l. A slice is stored as 4-byte words; word j of slice l sits at chunk + (j*32 + l)*4, so
// each load of the warp is one coalesced 128-byte line and every lane gets only its own values. Same bytes per row
// as the original type (rows stay row_bytes apart and self-contained). Only for K % 2048 == 0.
//
//   Q5L (Q5_K, 44 B/slice): words 0-9 the 64 quants q (0..31), value w at bit 5w; word 10 = sc0 | m0<<6 | sc1<<12 |
//        m1<<18 | byte (slice%4) of the super-block's (d, dmin) << 24 (the 4 slices of a super-block hold its 4 bytes).
//   Q4L (Q4_K, 36 B/slice): words 0-7 the quants (0..15), value w at bit 4w; word 8 as Q5L's word 10.
//   Q6L (Q6_K, 52.5 B/slice): words 0-11 the quants (0..63), value w at bit 6w; word 12 the four int8 scales of the
//        slice's 16-value groups; after the 13 word regions, one u16 per 4 slices: d.
//   I4L (IQ4_XS, 34 B/slice): words 0-7 the 4-bit table indices, value w at bit 4w; then one u16 per slice:
//        sc0 | sc1<<6 | nibble (slice%4) of d << 12.
//
// Values: dq8<T_xL> reproduces the original dequantization expression by expression (bit-identical; checked at load).
// Single-column kernels (decode) keep the lane's 64 activations in registers. Q4L/Q5L read each quant field as a
// denormal float: (w & (mask << p)) as float bits is q 2^p 2^-149 exactly, and with the activations scaled by 2^100
// the FFMA forms q x 2^(p-49) with the same single rounding as q x (power-of-two scaling is exact for normal numbers),
// so a weight costs one AND and one FFMA. Accumulators are kept per field position and scaled back exactly.
#pragma once

namespace solo {

template <int T> __host__ __device__ constexpr bool ls_type() { return T == T_Q4L || T == T_Q5L || T == T_Q6L || T == T_I4L; }
template <int T> __host__ __device__ constexpr int ls_words() { return T == T_Q4L ? 9 : T == T_Q5L ? 11 : T == T_Q6L ? 13 : 8; }
template <int T> __host__ __device__ constexpr int ls_chunk_bytes() { return 8 * sb_bytes<T>(); }

// Vectorized storage: each lane's words are grouped four at a time in lanes-contiguous regions
// (a warp's uint4 load covers 512 B of consecutive lanes); scalar regions hold the last words.
template <int T> __device__ __forceinline__ int ls_w_off(int l, int w) {
    if constexpr (T == T_Q5L) {
        if (w < 8) return (w >> 2) * 512 + l * 16 + (w & 3) * 4;
        if (w < 10) return 1024 + l * 8 + (w - 8) * 4;
        return 1280 + l * 4;
    } else if constexpr (T == T_Q6L) {
        if (w < 12) return (w >> 2) * 512 + l * 16 + (w & 3) * 4;
        return 1536 + l * 4;
    } else if constexpr (T == T_Q4L) {
        if (w < 8) return (w >> 2) * 512 + l * 16 + (w & 3) * 4;
        return 1024 + l * 4;
    } else {
        return (w >> 2) * 512 + l * 16 + (w & 3) * 4;
    }
}
template <int T> __device__ __forceinline__ const uint32_t* ls_wptr(const uint8_t* base, int l, int w) {
    return (const uint32_t*)(base + ls_w_off<T>(l, w));
}
template <int T> __device__ __forceinline__ uint32_t ls_wldg(const uint8_t* base, int l, int w) {
    return __ldg(ls_wptr<T>(base, l, w));
}
template <int T> __host__ __device__ constexpr int ls_dreg_off() { return T == T_Q5L ? 1280 : 1024; }

__device__ __forceinline__ uint4 ls_ldnc4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 ls_ldnc2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ls_ldnc32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ls_ldnc16(const void* p) {
    unsigned short v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ls_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}
#define SOLO_PRMT(a, b, sel) ls_prmt((a), (b), (sel))

// field of `bits` bits at bit position pos of the slice's words (pos + bits <= 32*NW)
template <int NW>
__device__ __forceinline__ uint32_t ls_field(const uint32_t (&q)[NW], int pos, int bits) {
    const int wd = pos / 32, sh = pos % 32;
    uint32_t v = q[wd] >> sh;
    if (sh + bits > 32) v |= q[wd + 1] << (32 - sh);
    return v & ((1u << bits) - 1);
}

// ------------------------------------------------------------------ packing: one thread per (row, slice)
template <int T>
__global__ void k_ls_pack(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int K, long nrows) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int ns = K / 64;
    if (t >= nrows * ns) return;
    const long r = t / ns;
    const int i = (int)(t % ns), c = i / 32, l = i % 32, g = i % 4;
    constexpr int SB = sb_bytes<T>();
    const size_t rb = (size_t)K / 256 * SB;
    const uint8_t* b = src + r * rb + (size_t)(i / 4) * SB;
    uint8_t* base = dst + r * rb + (size_t)c * ls_chunk_bytes<T>();
    uint32_t* wv = (uint32_t*)base;
    uint32_t q[13] = {0};
    auto put = [&](int w, uint32_t v, int bits) {
        const int bit = bits * w;
        q[bit / 32] |= v << (bit % 32);
        if (bit % 32 + bits > 32) q[bit / 32 + 1] |= v >> (32 - bit % 32);
    };
    if constexpr (T == T_Q4L || T == T_Q5L) {
        for (int w = 0; w < 64; ++w) {
            if constexpr (T == T_Q4L) {
                put(w, (b[16 + 32 * g + w % 32] >> (4 * (w / 32))) & 0xF, 4);
            } else {
                put(w, ((b[48 + 32 * g + w % 32] >> (4 * (w / 32))) & 0xF) | (((b[16 + w % 32] >> (2 * g + w / 32)) & 1) << 4), 5);
            }
        }
        uint8_t sc0, m0, sc1, m1;
        k4_scale_min(2 * g, b + 4, sc0, m0);
        k4_scale_min(2 * g + 1, b + 4, sc1, m1);
        constexpr int NQ = T == T_Q4L ? 8 : 10;
        for (int j = 0; j < NQ; ++j) *(uint32_t*)(base + ls_w_off<T>(l, j)) = q[j];
        *(uint32_t*)(base + ls_w_off<T>(l, NQ)) = sc0 | (m0 << 6) | (sc1 << 12) | (m1 << 18) | ((uint32_t)b[g] << 24);
    } else if constexpr (T == T_Q6L) {
        // block_q6_K: ql[128], qh[64], scales[16], d
        for (int w = 0; w < 64; ++w) {
            const int v = 64 * g + w, ip = v / 128, qq = (v % 128) / 32, l32 = v % 32;
            const uint8_t lb = b[64 * ip + (qq & 1) * 32 + l32];
            const uint32_t low = qq < 2 ? (lb & 0xF) : (lb >> 4);
            const uint32_t hi = (b[128 + 32 * ip + l32] >> (2 * qq)) & 3;
            put(w, low | (hi << 4), 6);
        }
        for (int j = 0; j < 12; ++j) *(uint32_t*)(base + ls_w_off<T>(l, j)) = q[j];
        const uint8_t* scb = b + 192 + 4 * g;  // blocks are 2-byte aligned only
        *(uint32_t*)(base + ls_w_off<T>(l, 12)) = scb[0] | (scb[1] << 8) | (scb[2] << 16) | ((uint32_t)scb[3] << 24);
        if (g == 0) ((uint16_t*)(base + 13 * 128))[l / 4] = *(const uint16_t*)(b + 208);
    } else {
        // block_iq4_xs: d, scales_h (u16), scales_l[4], qs[128]
        for (int w = 0; w < 64; ++w) {
            const int ib = 2 * g + w / 32, ww = w % 32;
            const uint8_t q4 = b[8 + 16 * ib + (ww & 15)];
            put(w, ww >= 16 ? (q4 >> 4) : (q4 & 0xF), 4);
        }
        const uint16_t sh = *(const uint16_t*)(b + 2);
        uint32_t sc[2];
        for (int h = 0; h < 2; ++h) {
            const int ib = 2 * g + h;
            sc[h] = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
        }
        for (int j = 0; j < 8; ++j) *(uint32_t*)(base + ls_w_off<T>(l, j)) = q[j];
        const uint32_t dn = (*(const uint16_t*)b >> (4 * g)) & 0xF;
        ((uint16_t*)(base + 8 * 128))[l] = (uint16_t)(sc[0] | (sc[1] << 6) | (dn << 12));
    }
}

// Q8L packing: one thread per (row, 256-value super-block): the 8 Q8_0 blocks' quants in order, then their 8 scales
static __global__ void k_q8l_pack(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int K, long nrows) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int ns = K / 256;
    if (t >= nrows * ns) return;
    const uint8_t* b = src + (size_t)t * 272;
    uint8_t* o = dst + (size_t)t * 272;
    for (int k = 0; k < 8; ++k) {
        for (int i = 0; i < 32; ++i) o[32 * k + i] = b[34 * k + 2 + i];
        o[256 + 2 * k] = b[34 * k];
        o[257 + 2 * k] = b[34 * k + 1];
    }
}

// ------------------------------------------------------------------ exact dequantization (GEMM tiles, checks)
// dq8<T_xL>(row, sb, j, v): values [256 sb + 8 j, +8), the same floats as dq8 of the original type
// Only the words of the 8 values are read (the GEMM tile loaders call this per 8 values).
#define SOLO_LS_DQ_HEAD(TT)                                                                                     \
    const int i = 4 * sb + j / 8, l = i % 32, g8 = j % 8;                                                       \
    const uint8_t* base = row + (size_t)(i / 32) * ls_chunk_bytes<TT>();                                        \
    const uint32_t* wv = (const uint32_t*)base;

// (d, dmin) half2 bits from the D words of the super-block's 4 slices (16 contiguous bytes)
__device__ __forceinline__ uint32_t ls_dd(const uint32_t* dw, int l) {
    const uint4 v = *(const uint4*)(dw + (l & ~3));
    return (v.x >> 24) | ((v.y >> 24) << 8) | ((v.z >> 24) << 16) | ((v.w >> 24) << 24);
}

template <> __device__ __forceinline__ void dq8<T_Q5L>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    SOLO_LS_DQ_HEAD(T_Q5L)
    const int bit0 = 40 * g8, w0 = bit0 / 32;
    const uint32_t q[2] = {ls_wldg<T_Q5L>(base, l, w0), ls_wldg<T_Q5L>(base, l, w0 + 1)};
    const uint32_t D = ls_wldg<T_Q5L>(base, l, 10), dd = ls_dd((const uint32_t*)(base + 1280), l);
    const half2 dm = *(const half2*)&dd;
    const float dall = __low2float(dm), dmin = __high2float(dm);
    const int h = g8 / 4;
    const uint8_t sc = (D >> (12 * h)) & 63, m = (D >> (12 * h + 6)) & 63;
    const float d1 = dall * sc;
    const float m1 = dmin * m;
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = d1 * (int)ls_field(q, bit0 % 32 + 5 * e, 5) - m1;
}

template <> __device__ __forceinline__ void dq8<T_Q4L>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    SOLO_LS_DQ_HEAD(T_Q4L)
    const uint32_t q = ls_wldg<T_Q4L>(base, l, g8);
    const uint32_t D = ls_wldg<T_Q4L>(base, l, 8), dd = ls_dd((const uint32_t*)(base + 1024), l);
    const half2 dm = *(const half2*)&dd;
    const float dall = __low2float(dm), dmin = __high2float(dm);
    const int h = g8 / 4;
    const uint8_t sc = (D >> (12 * h)) & 63, m = (D >> (12 * h + 6)) & 63;
    const float d1 = dall * sc;
    const float m1 = dmin * m;
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = d1 * (int)((q >> (4 * e)) & 0xF) - m1;
}

template <> __device__ __forceinline__ void dq8<T_Q6L>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    SOLO_LS_DQ_HEAD(T_Q6L)
    const int bit0 = 48 * g8, w0 = bit0 / 32;
    const uint32_t q[2] = {ls_wldg<T_Q6L>(base, l, w0), ls_wldg<T_Q6L>(base, l, w0 + 1)};
    const float d = __half2float(((const __half*)(base + 13 * 128))[l / 4]);
    const int8_t sc = (int8_t)(ls_wldg<T_Q6L>(base, l, 12) >> (8 * (g8 / 2)));
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = d * sc * ((int8_t)ls_field(q, bit0 % 32 + 6 * e, 6) - 32);
}

template <> __device__ __forceinline__ void dq8<T_I4L>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    SOLO_LS_DQ_HEAD(T_I4L)
    const uint32_t q = ls_wldg<T_I4L>(base, l, g8);
    const uint16_t* aux = (const uint16_t*)(base + 8 * 128);
    const uint2 a4 = *(const uint2*)(aux + (l & ~3));
    const uint32_t dbits = ((a4.x >> 12) & 0xF) | ((a4.x >> 28) << 4) | (((a4.y >> 12) & 0xF) << 8) | ((a4.y >> 28) << 12);
    const int sc = (aux[l] >> (6 * (g8 / 4))) & 63;
    const float d = (float)__ushort_as_half((unsigned short)dbits) * (sc - 32);
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = d * __ldg(kvalues_iq4nl + ((q >> (4 * e)) & 0xF));
}

// ------------------------------------------------------------------ per-lane slice data
// LSRow<T>: the lane's words of one row chunk (and Q6L's d)
template <int T> struct LSRow {
    uint32_t q[ls_words<T>()];
    uint32_t x = 0;  // Q6L: d (u16); I4L: the u16 scale word
};

template <int T>
__device__ __forceinline__ void ls_load(const uint8_t* __restrict__ chunk, int l, LSRow<T>& s) {
    if constexpr (T == T_Q5L) {
        const uint4 a = ls_ldnc4(chunk + l * 16), b = ls_ldnc4(chunk + 512 + l * 16);
        const uint2 c = ls_ldnc2(chunk + 1024 + l * 8);
        s.q[0]=a.x; s.q[1]=a.y; s.q[2]=a.z; s.q[3]=a.w;
        s.q[4]=b.x; s.q[5]=b.y; s.q[6]=b.z; s.q[7]=b.w;
        s.q[8]=c.x; s.q[9]=c.y; s.q[10]=ls_ldnc32(chunk + 1280 + l * 4);
    } else if constexpr (T == T_Q6L) {
        const uint4 a = ls_ldnc4(chunk + l * 16), b = ls_ldnc4(chunk + 512 + l * 16), c = ls_ldnc4(chunk + 1024 + l * 16);
        s.q[0]=a.x; s.q[1]=a.y; s.q[2]=a.z; s.q[3]=a.w;
        s.q[4]=b.x; s.q[5]=b.y; s.q[6]=b.z; s.q[7]=b.w;
        s.q[8]=c.x; s.q[9]=c.y; s.q[10]=c.z; s.q[11]=c.w;
        s.q[12]=ls_ldnc32(chunk + 1536 + l * 4);
        s.x=ls_ldnc16(chunk + 1664 + (l / 4) * 2);
    } else if constexpr (T == T_Q4L) {
        const uint4 a = ls_ldnc4(chunk + l * 16), b = ls_ldnc4(chunk + 512 + l * 16);
        s.q[0]=a.x; s.q[1]=a.y; s.q[2]=a.z; s.q[3]=a.w;
        s.q[4]=b.x; s.q[5]=b.y; s.q[6]=b.z; s.q[7]=b.w;
        s.q[8]=ls_ldnc32(chunk + 1024 + l * 4);
    } else {
        const uint4 a = ls_ldnc4(chunk + l * 16), b = ls_ldnc4(chunk + 512 + l * 16);
        s.q[0]=a.x; s.q[1]=a.y; s.q[2]=a.z; s.q[3]=a.w;
        s.q[4]=b.x; s.q[5]=b.y; s.q[6]=b.z; s.q[7]=b.w;
        s.x=ls_ldnc16(chunk + 1024 + l * 2);
    }
}

// the super-block's (d, dmin) for Q4L/Q5L (bytes spread over the 4 lanes of a super-block), as 2 floats
__device__ __forceinline__ float2 ls_dm(uint32_t D, int lane) {
    const uint32_t b = D >> 24;
    const uint32_t o1 = __shfl_xor_sync(0xffffffffu, b, 1);
    const uint32_t p = (lane & 1) ? (o1 | (b << 8)) : (b | (o1 << 8));
    const uint32_t o2 = __shfl_xor_sync(0xffffffffu, p, 2);
    const uint32_t dd = (lane & 2) ? (o2 | (p << 16)) : (p | (o2 << 16));
    return make_float2(__half2float(__ushort_as_half((unsigned short)(dd & 0xffff))),
                       __half2float(__ushort_as_half((unsigned short)(dd >> 16))));
}
// I4L's d (nibbles spread over the 4 lanes)
__device__ __forceinline__ float ls_i4_d(uint32_t aux, int lane) {
    const uint32_t nb = (aux >> 12) & 0xF;
    const uint32_t o1 = __shfl_xor_sync(0xffffffffu, nb, 1);
    const uint32_t p = (lane & 1) ? (o1 | (nb << 4)) : (nb | (o1 << 4));
    const uint32_t o2 = __shfl_xor_sync(0xffffffffu, p, 2);
    const uint32_t dd = (lane & 2) ? (o2 | (p << 8)) : (p | (o2 << 8));
    return __half2float(__ushort_as_half((unsigned short)dd));
}

// kvalues_iq4nl + 128 as bytes in 4 registers (table lookups with prmt)
struct I4Tab { uint32_t t[4]; };
__device__ __forceinline__ I4Tab i4_tab() {
    I4Tab r;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t w = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) w |= (uint32_t)(uint8_t)(kvalues_iq4nl[4 * k + b] + 128) << (8 * b);
        r.t[k] = w;
    }
    return r;
}
// four table bytes (value + 128) for the 4 indices in the low 16 bits of w
__device__ __forceinline__ uint32_t i4_look4(const I4Tab& tb, uint32_t w) {
    const uint32_t s = w & 0x7777u;
    const uint32_t lo = SOLO_PRMT(tb.t[0], tb.t[1], s), hi = SOLO_PRMT(tb.t[2], tb.t[3], s);
    return SOLO_PRMT(lo, hi, ((w >> 1) & 0x4444u) | 0x3210u);
}

constexpr uint32_t LS_MAGIC = 0x4B000000u;
// (w & m) | 2^23 as a float in one LOP3
__device__ __forceinline__ float ls_mfl(uint32_t w, uint32_t m) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(w), "r"(m), "r"(LS_MAGIC));
    return __uint_as_float(r);
}

// ------------------------------------------------------------------ single column: one lane-slice dot
// xs: the lane's 64 activations, scaled by 2^100 for Q4L/Q5L; sx0/sx1: unscaled sums of each 32-value half.
template <int T>
__device__ __forceinline__ float ls_dot1(const LSRow<T>& s, const float* xs, float sx0, float sx1, int lane,
                                         const I4Tab& tb, bool big = false) {
    if constexpr (T == T_Q5L || T == T_Q4L) {
        constexpr int NQ = T == T_Q4L ? 8 : 10;
        const uint32_t D = s.q[NQ];
        const float2 dm = ls_dm(D, lane);
        float s2[2];
        if constexpr (T == T_Q5L) {
            float a[2][4] = {};
#pragma unroll
            for (int wi = 0; wi < 16; ++wi) {
                const int bit = 20 * wi, wd = bit / 32, sh = bit % 32;
                const uint32_t win = sh == 0 ? s.q[wd] : __funnelshift_r(s.q[wd], wd + 1 < 10 ? s.q[wd + 1] : 0u, sh);
#pragma unroll
                for (int k = 0; k < 4; ++k) a[wi / 8][k] = fmaf(__uint_as_float(win & (31u << (5 * k))), xs[4 * wi + k], a[wi / 8][k]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) s2[h] = (a[h][0] * 0x1p49f + a[h][1] * 0x1p44f) + (a[h][2] * 0x1p39f + a[h][3] * 0x1p34f);
        } else {
            // word j: values 8j..8j+7, nibble k at bit 4k; nibbles 0-5 direct, 6-7 from w >> 24
            float a[2][6] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t w = s.q[j], w2 = w >> 24;
#pragma unroll
                for (int k = 0; k < 6; ++k) a[j / 4][k] = fmaf(__uint_as_float(w & (15u << (4 * k))), xs[8 * j + k], a[j / 4][k]);
#pragma unroll
                for (int k = 0; k < 2; ++k) a[j / 4][k] = fmaf(__uint_as_float(w2 & (15u << (4 * k))), xs[8 * j + 6 + k], a[j / 4][k]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h)
                s2[h] = ((a[h][0] * 0x1p49f + a[h][1] * 0x1p45f) + (a[h][2] * 0x1p41f + a[h][3] * 0x1p37f)) +
                        (a[h][4] * 0x1p33f + a[h][5] * 0x1p29f);
        }
        const float d1a = dm.x * (float)(D & 63), m1a = dm.y * (float)((D >> 6) & 63);
        const float d1b = dm.x * (float)((D >> 12) & 63), m1b = dm.y * (float)((D >> 18) & 63);
        if (big) {  // activations scaled by 2^40 instead of 2^100
            s2[0] *= 0x1p60f;
            s2[1] *= 0x1p60f;
        }
        return d1a * s2[0] - m1a * sx0 + (d1b * s2[1] - m1b * sx1);
    } else if constexpr (T == T_Q6L) {
        // q - 32 exact: (2^23 + q 2^p) 2^-p - (2^(23-p) + 32), one FFMA after the LOP3
        float a[4][2] = {};
#pragma unroll
        for (int wi = 0; wi < 16; ++wi) {
            const int bit = 24 * wi, wd = bit / 32, sh = bit % 32;
            const uint32_t win = sh == 0 ? s.q[wd] : __funnelshift_r(s.q[wd], wd + 1 < 12 ? s.q[wd + 1] : 0u, sh);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                // the magic holds fields below bit 23 only: the 4th field (bits 18-23) is shifted down first
                const float sc = k < 3 ? 1.0f / (float)(1 << (6 * k)) : 1.0f;
                const float f = k < 3 ? ls_mfl(win, 63u << (6 * k)) : ls_mfl(win >> 18, 63u);
                const float qv = fmaf(f, sc, -(8388608.0f * sc + 32.0f));
                a[wi / 4][k & 1] = fmaf(qv, xs[4 * wi + k], a[wi / 4][k & 1]);
            }
        }
        const float d = __half2float(__ushort_as_half((unsigned short)s.x));
        float r = 0.f;
#pragma unroll
        for (int g = 0; g < 4; ++g) r = fmaf(d * (float)(int8_t)(s.q[12] >> (8 * g)), a[g][0] + a[g][1], r);
        return r;
    } else {
        const float d = ls_i4_d(s.x, lane);
        float a[2][2] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const uint32_t bv = i4_look4(tb, s.q[j] >> (16 * hh));
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v = __uint_as_float(SOLO_PRMT(bv, LS_MAGIC, 0x7540u + k)) - (8388608.0f + 128.0f);
                    a[j / 4][k & 1] = fmaf(v, xs[8 * j + 4 * hh + k], a[j / 4][k & 1]);
                }
            }
        }
        const float da = d * (float)((int)(s.x & 63) - 32), db = d * (float)((int)((s.x >> 6) & 63) - 32);
        return da * (a[0][0] + a[0][1]) + db * (a[1][0] + a[1][1]);
    }
}

// ------------------------------------------------------------------ 8 quants of a slice group as bytes
// ls_g8: the 8 quants of group g8 (values 8 g8..+7 of the slice) as bytes (w0, w1), offset so that the value is
// scale * (byte - OFF) - min for the group: OFF is 0 (Q4L/Q5L), 32 (Q6L), 128 (I4L, bytes = table value + 128).
template <int T> __host__ __device__ constexpr float ls_off() { return T == T_Q6L ? 32.f : T == T_I4L ? 128.f : 0.f; }

template <int T>
__device__ __forceinline__ void ls_g8(const LSRow<T>& s, int g8, const I4Tab& tb, uint32_t& w0, uint32_t& w1) {
    if constexpr (T == T_Q4L || T == T_I4L) {
        const uint32_t w = s.q[g8];
        if constexpr (T == T_Q4L) {
            w0 = SOLO_PRMT(w & 0x0F0F0F0Fu, (w >> 4) & 0x0F0F0F0Fu, 0x5140u);
            w1 = SOLO_PRMT(w & 0x0F0F0F0Fu, (w >> 4) & 0x0F0F0F0Fu, 0x7362u);
        } else {
            w0 = i4_look4(tb, w);
            w1 = i4_look4(tb, w >> 16);
        }
    } else {
        constexpr int B = T == T_Q5L ? 5 : 6;
        uint32_t f[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) f[e] = ls_field(s.q, B * (8 * g8 + e), B);
        w0 = f[0] | (f[1] << 8) | (f[2] << 16) | (f[3] << 24);
        w1 = f[4] | (f[5] << 8) | (f[6] << 16) | (f[7] << 24);
    }
}

}  // namespace solo
