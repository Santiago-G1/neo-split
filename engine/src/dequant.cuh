// Project Neo: per-lane dequantization. dq8<T>(row, sb, j, v) writes the 8 consecutive values [256*sb + 8*j, +8)
// of a row (j = 0..31), so one warp decodes one 256-value super-block, lane j taking values 8j..8j+7.
//
// The block layouts and grid tables are ggml's (third_party/ggml/ggml-common.h, MIT). The arithmetic of each type
// follows llama.cpp's CUDA dequantizers (ggml/src/ggml-cuda/dequantize.cuh, MIT, commit d264076) operation for
// operation, so the values are the ones llama.cpp computes; tests/test_quant.cu checks them against ggml's CPU
// dequantization.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "../third_party/ggml/ggml-common.h"

#include "qtypes.h"

namespace solo {

__device__ __forceinline__ float bf16_to_f(uint16_t h) { return __uint_as_float(((uint32_t)h) << 16); }

template <int T> struct QT;  // compile-time block size and bytes
template <> struct QT<T_F32> { static constexpr int BLK = 1, BYTES = 4; };
template <> struct QT<T_F16> { static constexpr int BLK = 1, BYTES = 2; };
template <> struct QT<T_BF16> { static constexpr int BLK = 1, BYTES = 2; };
template <> struct QT<T_Q4_0> { static constexpr int BLK = 32, BYTES = 18; };
template <> struct QT<T_Q8_0> { static constexpr int BLK = 32, BYTES = 34; };
template <> struct QT<T_Q4_K> { static constexpr int BLK = 256, BYTES = 144; };
template <> struct QT<T_Q5_K> { static constexpr int BLK = 256, BYTES = 176; };
template <> struct QT<T_Q6_K> { static constexpr int BLK = 256, BYTES = 210; };
template <> struct QT<T_IQ2_XXS> { static constexpr int BLK = 256, BYTES = 66; };
template <> struct QT<T_IQ2_XS> { static constexpr int BLK = 256, BYTES = 74; };
template <> struct QT<T_IQ2_S> { static constexpr int BLK = 256, BYTES = 82; };
template <> struct QT<T_IQ3_XXS> { static constexpr int BLK = 256, BYTES = 98; };
template <> struct QT<T_IQ3_S> { static constexpr int BLK = 256, BYTES = 110; };
template <> struct QT<T_IQ4_XS> { static constexpr int BLK = 256, BYTES = 136; };
template <> struct QT<T_IQ1_M> { static constexpr int BLK = 256, BYTES = 56; };
template <> struct QT<T_Q4L> { static constexpr int BLK = 256, BYTES = 144; };
template <> struct QT<T_Q40L> { static constexpr int BLK = 256, BYTES = 144; };
template <> struct QT<T_Q5L> { static constexpr int BLK = 256, BYTES = 176; };
template <> struct QT<T_Q6L> { static constexpr int BLK = 256, BYTES = 210; };
template <> struct QT<T_I4L> { static constexpr int BLK = 256, BYTES = 136; };
template <> struct QT<T_Q8L> { static constexpr int BLK = 256, BYTES = 272; };

// bytes of 256 values of type T
template <int T> __host__ __device__ constexpr int sb_bytes() { return 256 / QT<T>::BLK * QT<T>::BYTES; }

__device__ __forceinline__ void k4_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

template <int T> __device__ __forceinline__ void dq8(const uint8_t* __restrict__ row, int sb, int j, float* v);

template <> __device__ __forceinline__ void dq8<T_F32>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const float4* p = (const float4*)(row) + (sb * 256 + 8 * j) / 4;
    float4 a = p[0], b = p[1];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

template <> __device__ __forceinline__ void dq8<T_F16>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    uint4 u = *((const uint4*)(row) + (sb * 256 + 8 * j) / 8);
    const half2* h = (const half2*)&u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(h[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
    }
}

template <> __device__ __forceinline__ void dq8<T_BF16>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    uint4 u = *((const uint4*)(row) + (sb * 256 + 8 * j) / 8);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = __uint_as_float(w[i] << 16);
        v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

template <> __device__ __forceinline__ void dq8<T_Q4_0>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const block_q4_0* b = (const block_q4_0*)row + sb * 8 + j / 4;
    const float d = __half2float(b->d);
    const int off = (j % 4) * 8;
    const bool hi = off >= 16;
    const uint8_t* q = b->qs + (off & 15);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = (float)((hi ? (q[i] >> 4) : (q[i] & 0xF)) - 8) * d;
}

// Q40L: Q4_0 lane-sliced (two 32-value blocks per lane). Group j of a 256-value super-block maps to lane
// (sb%8)*4 + (j/4)/2, block (j/4)&1 and word (j%4) of that lane's 16-byte half.
template <> __device__ __forceinline__ void dq8<T_Q40L>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const int chunk = sb / 8, in = sb % 8;
    const int blk = j / 4, word = j % 4;
    const int lane = in * 4 + blk / 2;
    const uint8_t* base = row + (size_t)chunk * 1152;
    const uint32_t w = *(const uint32_t*)(base + (blk & 1 ? 512 : 0) + lane * 16 + word * 4);
    const uint32_t sc = *(const uint32_t*)(base + 1024 + lane * 4);
    const float d = __half2float(blk & 1 ? *((const __half*)&sc + 1) : *(const __half*)&sc);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = (float)(((w >> (4 * i)) & 0xF) - 8) * d;
}

template <> __device__ __forceinline__ void dq8<T_Q8_0>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const block_q8_0* b = (const block_q8_0*)row + sb * 8 + j / 4;
    const float d = __half2float(b->d);
    const int8_t* q = b->qs + (j % 4) * 8;
    // two 4-byte loads (the block is 2-byte aligned only, so read as 2-byte pairs)
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = (float)q[i] * d;
}

// Q8L: super-block sb = 256 quants then 8 fp16 scales; same expression as Q8_0
template <> __device__ __forceinline__ void dq8<T_Q8L>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const uint8_t* b = row + (size_t)sb * 272;
    const float d = __half2float(((const __half*)(b + 256))[j / 4]);
    const uint2 w = *(const uint2*)(b + 8 * j);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = (float)(int8_t)(w.x >> (8 * i)) * d;
        v[i + 4] = (float)(int8_t)(w.y >> (8 * i)) * d;
    }
}

template <> __device__ __forceinline__ void dq8<T_Q4_K>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const block_q4_K* x = (const block_q4_K*)row + sb;
    const int g = j / 8;          // 64-value group
    const int w = (j % 8) * 8;    // offset in the group
    const int hi = w >= 32;
    const int l = w & 31;
    const float dall = __low2float(x->dm);
    const float dmin = __high2float(x->dm);
    uint8_t sc, m;
    k4_scale_min(2 * g + hi, x->scales, sc, m);
    const float d1 = dall * sc;
    const float m1 = dmin * m;
    const uint8_t* q = x->qs + 32 * g + l;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = d1 * (hi ? (q[i] >> 4) : (q[i] & 0xF)) - m1;
}

template <> __device__ __forceinline__ void dq8<T_Q5_K>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const block_q5_K* x = (const block_q5_K*)row + sb;
    const int g = j / 8;
    const int w = (j % 8) * 8;
    const int hi = w >= 32;
    const int l = w & 31;
    const float dall = __low2float(x->dm);
    const float dmin = __high2float(x->dm);
    uint8_t sc, m;
    k4_scale_min(2 * g + hi, x->scales, sc, m);
    const float d1 = dall * sc;
    const float m1 = dmin * m;
    const uint8_t* ql = x->qs + 32 * g + l;
    const uint8_t* qh = x->qh + l;
    const uint8_t hm = 1 << (2 * g + hi);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = d1 * ((hi ? (ql[i] >> 4) : (ql[i] & 0xF)) + (qh[i] & hm ? 16 : 0)) - m1;
}

template <> __device__ __forceinline__ void dq8<T_Q6_K>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const block_q6_K* x = (const block_q6_K*)row + sb;
    const int ip = j / 16;             // 128-value half
    const int qq = (j % 16) / 4;       // quarter of 32 in the half
    const int l = (j % 4) * 8;         // offset in the quarter
    const float d = __half2float(x->d);
    const uint8_t* ql = x->ql + 64 * ip + (qq & 1) * 32 + l;
    const uint8_t* qh = x->qh + 32 * ip + l;
    const int shift = 2 * qq;
    const int8_t* sc = x->scales + 8 * ip + 2 * qq;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int is = (l + i) / 16;
        const int low = qq < 2 ? (ql[i] & 0xF) : (ql[i] >> 4);
        v[i] = d * sc[is] * ((int8_t)(low | (((qh[i] >> shift) & 3) << 4)) - 32);
    }
}

template <> __device__ __forceinline__ void dq8<T_IQ2_XXS>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const block_iq2_xxs* x = (const block_iq2_xxs*)row + sb;
    const int il = j % 4, ib = j / 4;
    const uint16_t* q2 = x->qs + 4 * ib;
    const uint8_t* aux8 = (const uint8_t*)q2;
    const uint2 gv = __ldg((const uint2*)(iq2xxs_grid + aux8[il]));
    const uint8_t* grid = (const uint8_t*)&gv;
    const uint32_t aux32 = q2[2] | (q2[3] << 16);
    const float d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = __ldg(ksigns_iq2xs + ((aux32 >> 7 * il) & 127));
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = d * grid[i] * ((signs >> i) & 1 ? -1.f : 1.f);
}

template <> __device__ __forceinline__ void dq8<T_IQ2_XS>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const block_iq2_xs* x = (const block_iq2_xs*)row + sb;
    const int il = j % 4, ib = j / 4;
    const uint16_t* q2 = x->qs + 4 * ib;
    const uint2 gv = __ldg((const uint2*)(iq2xs_grid + (q2[il] & 511)));
    const uint8_t* grid = (const uint8_t*)&gv;
    const float d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = __ldg(ksigns_iq2xs + (q2[il] >> 9));
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = d * grid[i] * ((signs >> i) & 1 ? -1.f : 1.f);
}

template <> __device__ __forceinline__ void dq8<T_IQ2_S>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const block_iq2_s* x = (const block_iq2_s*)row + sb;
    const int il = j % 4, ib = j / 4;
    const uint2 gv = __ldg((const uint2*)(iq2s_grid + (x->qs[4 * ib + il] | ((x->qh[ib] << (8 - 2 * il)) & 0x300))));
    const uint8_t* grid = (const uint8_t*)&gv;
    const float d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = x->qs[QK_K / 8 + 4 * ib + il];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = d * grid[i] * ((signs >> i) & 1 ? -1.f : 1.f);
}

template <> __device__ __forceinline__ void dq8<T_IQ3_XXS>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const block_iq3_xxs* x = (const block_iq3_xxs*)row + sb;
    const int il = j % 4, ib = j / 4;
    const uint8_t* q3 = x->qs + 8 * ib;
    const uint16_t* gas = (const uint16_t*)(x->qs + QK_K / 4) + 2 * ib;
    const uint32_t g1v = __ldg(iq3xxs_grid + q3[2 * il + 0]);
    const uint8_t* grid1 = (const uint8_t*)&g1v;
    const uint32_t g2v = __ldg(iq3xxs_grid + q3[2 * il + 1]);
    const uint8_t* grid2 = (const uint8_t*)&g2v;
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = __ldg(ksigns_iq2xs + ((aux32 >> 7 * il) & 127));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i + 0] = d * grid1[i] * ((signs >> i) & 1 ? -1.f : 1.f);
        v[i + 4] = d * grid2[i] * ((signs >> (i + 4)) & 1 ? -1.f : 1.f);
    }
}

template <> __device__ __forceinline__ void dq8<T_IQ3_S>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const block_iq3_s* x = (const block_iq3_s*)row + sb;
    const int il = j % 4, ib = j / 4;
    const uint8_t* qs = x->qs + 8 * ib;
    const uint32_t g1v = __ldg(iq3s_grid + (qs[2 * il + 0] | ((x->qh[ib] << (8 - 2 * il)) & 256)));
    const uint8_t* grid1 = (const uint8_t*)&g1v;
    const uint32_t g2v = __ldg(iq3s_grid + (qs[2 * il + 1] | ((x->qh[ib] << (7 - 2 * il)) & 256)));
    const uint8_t* grid2 = (const uint8_t*)&g2v;
    const float d = (float)x->d * (1 + 2 * ((x->scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
    const uint8_t signs = x->signs[4 * ib + il];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i + 0] = d * grid1[i] * ((signs >> i) & 1 ? -1.f : 1.f);
        v[i + 4] = d * grid2[i] * ((signs >> (i + 4)) & 1 ? -1.f : 1.f);
    }
}

template <> __device__ __forceinline__ void dq8<T_IQ1_M>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const block_iq1_m* x = (const block_iq1_m*)row + sb;
    const int il = j % 4, ib = j / 4;
    const uint16_t* sc = (const uint16_t*)x->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int ib16 = 2 * ib + il / 2;
    const float d = (float)scale.f16 * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    const float delta = x->qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*)grid32;
    grid32[0] = __ldg(iq1s_grid_gpu + (x->qs[4 * ib + il] | (((x->qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)));
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = d * (q[i] + delta);
}

template <> __device__ __forceinline__ void dq8<T_IQ4_XS>(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    const block_iq4_xs* x = (const block_iq4_xs*)row + sb;
    const int ib = j / 4;            // 32-value sub-block
    const int w = (j % 4) * 8;       // offset in it
    const int hi = w >= 16;
    const uint8_t* q4 = x->qs + 16 * ib + (w & 15);
    const float d = (float)x->d * ((((x->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x->scales_h >> 2 * ib) & 3) << 4)) - 32);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = d * __ldg(kvalues_iq4nl + (hi ? (q4[i] >> 4) : (q4[i] & 0xf)));
}

}  // namespace solo

#include "ls.cuh"
#ifndef SOLO_NO_I3L  // tests/bench_ls.cu carries its own I3L prototype
#include "i3l.cuh"
#include "d2l.cuh"
#endif
