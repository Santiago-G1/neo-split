// Project Muse: optional high-precision Q4_K GEMM via dequant-to-F32 + cuBLAS SGEMM.
// Used as a diagnostic/quality mode; the fast path remains the half2 kernel.
#pragma once

#include <cstdint>

namespace muse {

// Y [N][M] = X [N][K] * dequant(W [M][K])^T. Wf32 is a scratch buffer of M*K floats.
void gemm_q4k_sgemm(const uint8_t * W, int M, int K, const float * X, int N, float * Y, float * Wf32);
// Tiled version for very large M (output head); Wf32 needs tile_rows*K floats.
void gemm_q4k_sgemm_tiled(const uint8_t * W, int M, int K, const float * X, int N, float * Y,
                          float * Wf32, int tile_rows, int y_stride);

} // namespace muse
