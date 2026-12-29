// Project Muse: dequant Q4_K -> F32 and optional cuBLAS SGEMM diagnostic path.
#include "gemm_f32.h"
#include "muse_q4k.cuh"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>

namespace muse {

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__global__ void __launch_bounds__(256) k_dequant_q4k(const uint8_t * W, float * Wf) {
    const size_t idx = blockIdx.x;
    const block_q4_K * b = ((const block_q4_K *) W) + idx;
    const int s = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    float sc, mn;
    q4k_scale_min(s, b->scales, sc, mn);
    const float d = __low2float(b->dm) * sc;
    const float m = __high2float(b->dm) * mn;
    const int g = s >> 1;
    const int hi = s & 1;
    const uint8_t byte = b->qs[32 * g + l];
    const int q = hi ? (byte >> 4) : (byte & 0xF);
    Wf[idx * 256 + threadIdx.x] = d * q - m;
}

cublasHandle_t get_handle(int dev) {
    static cublasHandle_t handles[16] = {};
    static std::mutex mtx;
    std::lock_guard<std::mutex> lk(mtx);
    if (!handles[dev]) {
        const cublasStatus_t st0 = cublasCreate(&handles[dev]);
        if (st0 != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate failed");
        cublasSetStream(handles[dev], 0);
    }
    return handles[dev];
}

} // namespace

void gemm_q4k_sgemm(const uint8_t * W, int M, int K, const float * X, int N, float * Y, float * Wf32) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0 || K % 256 != 0) throw std::runtime_error("gemm_q4k_sgemm: K must be a multiple of 256");
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    if (dev < 0 || dev >= 16) throw std::runtime_error("gemm_q4k_sgemm: unsupported device id");
    cublasHandle_t h = get_handle(dev);

    const size_t blocks = (size_t) M * (K / 256);
    k_dequant_q4k<<<(unsigned) blocks, 256>>>(W, Wf32);
    ck(cudaGetLastError(), "k_dequant_q4k");

    const float alpha = 1.f, beta = 0.f;
    const cublasStatus_t st = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N,
                                          M, N, K, &alpha, Wf32, K, X, K, &beta, Y, M);
    if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasSgemm failed");
}

void gemm_q4k_sgemm_tiled(const uint8_t * W, int M, int K, const float * X, int N, float * Y,
                          float * Wf32, int tile_rows, int y_stride) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0 || K % 256 != 0) throw std::runtime_error("gemm_q4k_sgemm_tiled: K must be a multiple of 256");
    if (tile_rows <= 0 || y_stride < M) throw std::runtime_error("gemm_q4k_sgemm_tiled: bad tile/stride");
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    if (dev < 0 || dev >= 16) throw std::runtime_error("gemm_q4k_sgemm_tiled: unsupported device id");
    cublasHandle_t h = get_handle(dev);

    const size_t row_bytes = (size_t) (K / 256) * 144;
    const float alpha = 1.f, beta = 0.f;
    for (int m0 = 0; m0 < M; m0 += tile_rows) {
        const int mt = std::min(tile_rows, M - m0);
        const size_t blocks = (size_t) mt * (K / 256);
        k_dequant_q4k<<<(unsigned) blocks, 256>>>(W + (size_t) m0 * row_bytes, Wf32);
        ck(cudaGetLastError(), "k_dequant_q4k tiled");
        const cublasStatus_t st = cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N,
                                              mt, N, K, &alpha, Wf32, K, X, K, &beta, Y + m0, y_stride);
        if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasSgemm tiled failed");
    }
}

} // namespace muse
