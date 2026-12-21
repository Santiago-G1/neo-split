// Project Neo: host-side row dequantization for the embeddings that live outside VRAM.
// The model's token embedding and per-layer (n-gram) table are stored quantized in the operator's
// GGUF (Q5_K, Q8_0 and IQ4_NL); the forward pass uploads one BF16 row per token, so they are decoded here.
#pragma once
#include "qtypes.h"

#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace solo {

// IQ4_NL: 32 values per 18-byte block (fp16 scale + 16 packed nibbles)
static constexpr int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                       1,   13,   25,   38,   53,   69,   89,  113};

static inline uint16_t f32_to_f16(float f) { return __half_as_ushort(__float2half_rn(f)); }

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);  // round to nearest even
    return (uint16_t)(u >> 16);
}

static inline void q5k_scales(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static inline void dequant_q5k_row(const uint8_t* row, int64_t n, uint16_t* out) {
    const int nb = (int)(n / 256);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 176;
        const float d = __half2float(*(const __half*)p);
        const float dmin = __half2float(*(const __half*)(p + 2));
        const uint8_t* scales = p + 4;
        const uint8_t* qh = p + 16;
        const uint8_t* qs = p + 48;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc, m;
            q5k_scales(2 * j, scales, &sc, &m);
            const float d1 = d * sc, m1 = dmin * m;
            q5k_scales(2 * j + 1, scales, &sc, &m);
            const float d2 = d * sc, m2 = dmin * m;
            const uint8_t u1 = (uint8_t)(1u << (2 * j)), u2 = (uint8_t)(2u << (2 * j));
            for (int l = 0; l < 32; ++l) {
                const int q = (qs[j * 32 + l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
                out[b * 256 + j * 64 + l] = f32_to_f16(d1 * q - m1);
            }
            for (int l = 0; l < 32; ++l) {
                const int q = (qs[j * 32 + l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                out[b * 256 + j * 64 + 32 + l] = f32_to_f16(d2 * q - m2);
            }
        }
    }
}

static inline void dequant_q5k_row_f32(const uint8_t* row, int64_t n, float* out) {
    const int nb = (int)(n / 256);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 176;
        const float d = __half2float(*(const __half*)p);
        const float dmin = __half2float(*(const __half*)(p + 2));
        const uint8_t* scales = p + 4;
        const uint8_t* qh = p + 16;
        const uint8_t* qs = p + 48;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc, m;
            q5k_scales(2 * j, scales, &sc, &m);
            const float d1 = d * sc, m1 = dmin * m;
            q5k_scales(2 * j + 1, scales, &sc, &m);
            const float d2 = d * sc, m2 = dmin * m;
            const uint8_t u1 = (uint8_t)(1u << (2 * j)), u2 = (uint8_t)(2u << (2 * j));
            for (int l = 0; l < 32; ++l) {
                const int q = (qs[j * 32 + l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
                out[b * 256 + j * 64 + l] = d1 * q - m1;
            }
            for (int l = 0; l < 32; ++l) {
                const int q = (qs[j * 32 + l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                out[b * 256 + j * 64 + 32 + l] = d2 * q - m2;
            }
        }
    }
}

static inline void dequant_iq4nl_row_f32(const uint8_t* row, int64_t n, float* out) {
    const int nb = (int)(n / 32);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 18;
        const float d = __half2float(*(const __half*)p);
        const uint8_t* qs = p + 2;
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j] = d * kIQ4NL[qs[j] & 0xF];
            out[b * 32 + 16 + j] = d * kIQ4NL[qs[j] >> 4];
        }
    }
}

static inline void dequant_q8_0_row_f32(const uint8_t* row, int64_t n, float* out) {
    const int nb = (int)(n / 32);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 34;
        const float d = __half2float(*(const __half*)p);
        const int8_t* qs = (const int8_t*)(p + 2);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float)qs[j];
    }
}

static inline void dequant_row_f32(uint32_t type, const uint8_t* row, int64_t n, float* out) {
    switch (type) {
        case T_BF16:
            for (int64_t i = 0; i < n; ++i) {
                uint32_t u = (uint32_t)((const uint16_t*)row)[i] << 16;
                memcpy(&out[i], &u, 4);
            }
            return;
        case T_F16:
            for (int64_t i = 0; i < n; ++i) out[i] = __half2float(*(const __half*)(row + i * 2));
            return;
        case T_Q5_K: dequant_q5k_row_f32(row, n, out); return;
        case T_Q8_0: dequant_q8_0_row_f32(row, n, out); return;
        case T_IQ4_NL: dequant_iq4nl_row_f32(row, n, out); return;
        default: throw std::runtime_error("dequant_row_f32: unsupported outer embedding type");
    }
}

static inline void dequant_iq4nl_row(const uint8_t* row, int64_t n, uint16_t* out) {
    const int nb = (int)(n / 32);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 18;
        const float d = __half2float(*(const __half*)p);
        const uint8_t* qs = p + 2;
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j] = f32_to_f16(d * kIQ4NL[qs[j] & 0xF]);
            out[b * 32 + 16 + j] = f32_to_f16(d * kIQ4NL[qs[j] >> 4]);
        }
    }
}

static inline void dequant_q8_0_row(const uint8_t* row, int64_t n, uint16_t* out) {
    const int nb = (int)(n / 32);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 34;
        const float d = __half2float(*(const __half*)p);
        const int8_t* qs = (const int8_t*)(p + 2);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = f32_to_f16(d * (float)qs[j]);
    }
}

// Decode one row of `n` values of `type` into BF16; only the types the outer embeddings use.
static inline void dequant_row_bf16(uint32_t type, const uint8_t* row, int64_t n, uint16_t* out) {
    switch (type) {
        case T_BF16:
            for (int64_t i = 0; i < n; ++i) {
                uint32_t u = (uint32_t)((const uint16_t*)row)[i] << 16;
                float f;
                memcpy(&f, &u, 4);
                out[i] = f32_to_f16(f);
            }
            return;
        case T_F16:
            for (int64_t i = 0; i < n; ++i) out[i] = f32_to_bf16(__half2float(*(const __half*)(row + i * 2)));
            return;
        case T_Q5_K:
            dequant_q5k_row(row, n, out);
            return;
        case T_Q8_0:
            dequant_q8_0_row(row, n, out);
            return;
        case T_IQ4_NL:
            dequant_iq4nl_row(row, n, out);
            return;
        default:
            throw std::runtime_error("dequant_row_bf16: unsupported outer embedding type");
    }
}

}  // namespace solo
