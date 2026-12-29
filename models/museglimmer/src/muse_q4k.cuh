// Project Muse: Q4_K block layout and helpers for the half2 prefill GEMM.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

namespace muse {

constexpr int QK_K = 256;

struct alignas(2) block_q4_K {
    __half2 dm;          // d (low half), dmin (high half)
    uint8_t scales[12];  // 6-bit scale/min pairs
    uint8_t qs[128];     // 4-bit quants: 4 groups of 64 values
};
static_assert(sizeof(block_q4_K) == 144, "Q4_K block must be 144 bytes");

// j is the sub-block index 0..7 (each sub-block is 32 values).
__device__ __forceinline__ void q4k_scale_min(int j, const uint8_t * q, float & d, float & m) {
    int sc, mn;
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
    d = (float) sc;
    m = (float) mn;
}

// Fetch 8 consecutive Q4_K values starting at k (k must be a multiple of 8 and stay
// inside a 32-value sub-block). Returns the 8 integer quants and the fp32 d/m pair.
__device__ __forceinline__ void q4k_fetch8(const uint8_t * row, int k, float q[8], float & d, float & m) {
    const int sb = k >> 8;
    const int s = (k & 255) >> 5;
    const block_q4_K * b = (const block_q4_K *) (row + (size_t) sb * sizeof(block_q4_K));
    float sc, mn;
    q4k_scale_min(s, b->scales, sc, mn);
    d = __low2float(b->dm) * sc;
    m = __high2float(b->dm) * mn;

    const int g = s >> 1;
    const int hi = s & 1;
    const int l = k & 31;
    const uint8_t * p = b->qs + 32 * g + l;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        q[e] = (float) (hi ? (p[e] >> 4) : (p[e] & 0xF));
    }
}

// Dequantize one value of a Q4_K row (used for embedding lookups).
__device__ __forceinline__ float q4k_value(const uint8_t * row, int k) {
    const int sb = k >> 8;
    const int s = (k & 255) >> 5;
    const block_q4_K * b = (const block_q4_K *) (row + (size_t) sb * sizeof(block_q4_K));
    float sc, mn;
    q4k_scale_min(s, b->scales, sc, mn);
    const float d = __low2float(b->dm) * sc;
    const float m = __high2float(b->dm) * mn;
    const int g = s >> 1;
    const int hi = s & 1;
    const int l = k & 31;
    const uint8_t byte = b->qs[32 * g + l];
    const int q = hi ? (byte >> 4) : (byte & 0xF);
    return d * (float) q - m;
}

} // namespace muse
