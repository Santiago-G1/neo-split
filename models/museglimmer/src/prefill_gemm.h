// Project Muse: half2 Q4_K prefill GEMM (own implementation).
#pragma once

#include <cstdint>

namespace muse {

// X is [rows][K] float32; K must be a multiple of 256.
// Xh: [rows][K] fp16, sinv: [rows][K/256] fp32, xs16: [rows][K/16] fp32.
void prepare_activations(const float * X, int rows, int K, void * Xh, void * sinv, void * xs16);

// W is [M][K] Q4_K data (row-major, 144 B per 256 values).
// Y is [N][M] float32. If add is true, Y += W X; otherwise Y = W X.
void gemm_q4k_h2_prepared(const uint8_t * W, int M, int K,
                          const void * Xh, const void * sinv, const void * xs16,
                          int N, float * Y, bool add);

// Experimental folded-half GEMM path: Q4_K weights are dequantized to half, activations
// prescaled once per row by a power of two, and half2 products fold to fp32 every 256 K.
void prescale_activations_fold(const float * X, int rows, int K, void * X16, float * cs);
void rms_norm_prescale_fold(const float * X, const float * W, int rows, int cols, float eps,
                            void * X16, float * cs, float * norm_out);
// Chained RMSNorm(post)+residual add followed by the next RMSNorm+prescale.
void rms_norm_add_prescale_fold(const float * X, const float * R, const float * W1,
                                const float * W2, int rows, int cols, float eps1, float eps2,
                                float * out, float * norm1_out,
                                void * X16, float * cs, float * norm2_out);
void sigmoid_gate_prescale_fold(const float * X, const float * gate, int rows, int cols,
                                void * X16, float * cs, float * gated_out);
// H64 FWHT applied to each 64-value segment of X, then sigmoid gate + row prescale.
void fwht64_sigmoid_gate_prescale_fold(const float * X, const float * gate, int rows, int cols,
                                       void * X16, float * cs, float * gated_out);
void swiglu_prescale_fold(const float * gate, const float * up, int rows, int cols,
                          void * X16, float * cs, float * glu_out);
void rms_norm_add_fold(const float * X, const float * R, const float * W, int rows, int cols,
                       float eps, float * out, float * norm_out);
void dequantize_q4k_half(const void * W, int M, int K, void * Whalf);
// Single-token Q4_K matvec: y[M] = W[M][K] * x[K] (FP32 accumulate, no weight dequant buffer).
void gemv_q4k(const void * W, int M, int K, const float * x, float * y);
void gemm_fold_half(const void * Whalf, int M, int K, const void * X16, const float * cs,
                    int N, float * Y, bool add);
// Split epilogue: rows [0,Mhalf) go to Y0, rows [Mhalf,M) go to Y1 (both with stride Mhalf).
void gemm_fold_half_split(const void * Whalf, int M, int K, const void * X16, const float * cs,
                          int N, float * Y0, float * Y1, int Mhalf, bool add);
int fold_choose_bn(int M, int N);

} // namespace muse
