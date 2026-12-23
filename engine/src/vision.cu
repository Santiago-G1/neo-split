// Project Neo: the qwen3vl_merger vision tower (mmproj) on the GPU.
//
// Contract reproduced from llama.cpp's mtmd (tools/mtmd/models/qwen3vl.cpp, mtmd-image.cpp):
//   patch conv (W0+W1) + patch bias + learned 48x48 position embedding (bilinear, align_corners),
//   rows reordered 2x2-block-major (q = dx + 2*dy), 27 pre-LN blocks with 2D M-RoPE and full
//   (bidirectional) attention, post-LN, then the merger: 4 consecutive rows -> one 4608 token,
//   mm.0 (+bias, GELU) -> mm.2 (+bias) = 2048-wide decoder rows.
// The preprocessor (smart_resize + pillow bicubic + normalize) runs on the server.
#include "vision.h"

#include "gguf.h"
#include "util.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace solo {
namespace {

constexpr int PATCH = 16;
constexpr float VEPS = 1e-6f;
constexpr int N_LAYER = 27;
constexpr int N_EMBD = 1152;
constexpr int N_HEAD = 16;
constexpr int D_HEAD = 72;
constexpr int N_FF = 4304;

// ---------------------------------------------------------------- kernels

// patches[p][j]: j = kx + 16*(ky + 16*c); p = q + 4*(i + (npx/2)*z)
__global__ void k_patchify(const float* __restrict__ img, float* __restrict__ pat, int nx, int ny, int npx) {
    const int p = blockIdx.x;
    const int q = p & 3, blk = p >> 2;
    const int i = blk % (npx >> 1), z = blk / (npx >> 1);
    const int x0 = ((i << 1) + (q & 1)) * PATCH;
    const int y0 = ((z << 1) + (q >> 1)) * PATCH;
    const int plane = nx * ny;
    float* dst = pat + (size_t)p * (3 * PATCH * PATCH);
    for (int t = threadIdx.x; t < 3 * PATCH * PATCH; t += blockDim.x) {
        const int kx = t & 15, ky = (t >> 4) & 15, c = t >> 8;
        dst[t] = img[(size_t)c * plane + (size_t)(y0 + ky) * nx + (x0 + kx)];
    }
}

__device__ __forceinline__ float w2f(const __half v) { return __half2float(v); }
__device__ __forceinline__ float w2f(const float v) { return v; }

// C[m][n] = sum_k A[m][k] * W[n][k] (+ bias[n], optional GELU); both operands K-contiguous
template <typename WT, int BKT = 32, int TN = 8>
__global__ void __launch_bounds__(256) k_gemm_nt(const float* __restrict__ A, int lda, const WT* __restrict__ W,
                                                 int ldw, const float* __restrict__ bias, float* __restrict__ C,
                                                 int ldc, int M, int N, int K, int act, int za = 0, int zb = 0,
                                                 int zc = 0) {
    constexpr int BM = 128, BN = 16 * TN, BK = BKT;
    if (blockIdx.z) {
        A += (size_t)blockIdx.z * za;
        W += (size_t)blockIdx.z * zb;
        C += (size_t)blockIdx.z * zc;
    }
    const int tx = threadIdx.x, ty = threadIdx.y;  // 16 x 16
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    __shared__ float As[BK][BM + 4];
    __shared__ float Ws[BK][BN + 4];
    float acc[8][TN];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0.f;

    const int tid = tx + ty * 16;
    for (int k0 = 0; k0 < K; k0 += BK) {
        // 128 rows x 32 k per tile: each thread copies 16 A and 16 W values, 4 at a time along k
        {
            const int r = tid & 127;              // row (0..127)
            const int c4 = (tid >> 7) * 4;
#pragma unroll
            for (int g = 0; g < BK / 8; g++) {
                const int c = c4 + g * 8;
                const int kk = k0 + c;
                float4 va = make_float4(0.f, 0.f, 0.f, 0.f);
                if (m0 + r < M && kk + 3 < K) {
                    va = *(const float4*)(A + (size_t)(m0 + r) * lda + kk);
                } else if (m0 + r < M) {
                    float* d = (float*)&va;
                    for (int q = 0; q < 4; q++)
                        if (kk + q < K) d[q] = A[(size_t)(m0 + r) * lda + kk + q];
                }
                As[c][r] = va.x;
                As[c + 1][r] = va.y;
                As[c + 2][r] = va.z;
                As[c + 3][r] = va.w;
            }
        }
        // W tile: BN rows x BK columns (scalar: valid for any BN multiple of 16)
        {
            const int kk = min(BK, K - k0);
            for (int t = tid; t < BN * BK; t += 256) {
                const int r = t / BK, c = t % BK;
                Ws[c][r] = (n0 + r < N && c < kk) ? w2f(W[(size_t)(n0 + r) * ldw + k0 + c]) : 0.f;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[8], w[TN];
#pragma unroll
            for (int i = 0; i < 8; i++) a[i] = As[k][ty * 8 + i];
#pragma unroll
            for (int j = 0; j < TN; j++) w[j] = Ws[k][tx * TN + j];
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < TN; j++) acc[i][j] += a[i] * w[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int m = m0 + ty * 8 + i;
        if (m >= M) break;
#pragma unroll
        for (int j = 0; j < TN; j++) {
            const int n = n0 + tx * TN + j;
            if (n >= N) continue;
            float v = acc[i][j] + (bias ? bias[n] : 0.f);
            if (act == 1) v = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
            C[(size_t)m * ldc + n] = v;
        }
    }
}

// C[m][n] = sum_k A[m][k] * B[k][n]; B is K-major (rows of N floats), used for P @ V
template <int BKT = 32>
__global__ void __launch_bounds__(256) k_gemm_nn(const float* __restrict__ A, int lda, const float* __restrict__ B,
                                                 int ldb, float* __restrict__ C, int ldc, int M, int N, int K,
                                                 int za = 0, int zb = 0, int zc = 0,
                                                 const float* __restrict__ inv = nullptr, int lza = 0) {
    constexpr int BM = 128, BN = 128, BK = BKT;
    if (blockIdx.z) {
        A += (size_t)blockIdx.z * za;
        B += (size_t)blockIdx.z * zb;
        C += (size_t)blockIdx.z * zc;
        if (inv) inv += (size_t)blockIdx.z * lza;
    }
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    __shared__ float As[BK][BM + 4];
    __shared__ float Bs[BK][BN + 4];
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.f;
    const int tid = tx + ty * 16;
    for (int k0 = 0; k0 < K; k0 += BK) {
        {
            const int r = tid & 127;
            const int c4 = (tid >> 7) * 4;  // (0,4): two threads cover the 32 k of a 128-row tile
#pragma unroll
            for (int g = 0; g < BK / 8; g++) {
                const int c = c4 + g * 8;
                const int kk = k0 + c;
                float4 va = make_float4(0.f, 0.f, 0.f, 0.f);
                if (m0 + r < M && kk + 3 < K) va = *(const float4*)(A + (size_t)(m0 + r) * lda + kk);
                else if (m0 + r < M) {
                    float* d = (float*)&va;
                    for (int q = 0; q < 4; q++)
                        if (kk + q < K) d[q] = A[(size_t)(m0 + r) * lda + kk + q];
                }
                As[c][r] = va.x; As[c + 1][r] = va.y; As[c + 2][r] = va.z; As[c + 3][r] = va.w;
            }
        }
        {
            const int n4 = (tid & 31) * 4;      // 4 consecutive n
            const int kg = tid >> 5;            // 0..7
#pragma unroll
            for (int g = 0; g < BK / 8; g++) {
                const int k = kg + 8 * g;
                const int kk = k0 + k;
                float4 vb = make_float4(0.f, 0.f, 0.f, 0.f);
                if (n0 + n4 + 3 < N && kk < K) vb = *(const float4*)(B + (size_t)kk * ldb + n0 + n4);
                Bs[k][n4] = vb.x;
                Bs[k][n4 + 1] = vb.y;
                Bs[k][n4 + 2] = vb.z;
                Bs[k][n4 + 3] = vb.w;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[8], w[8];
#pragma unroll
            for (int i = 0; i < 8; i++) a[i] = As[k][ty * 8 + i];
#pragma unroll
            for (int j = 0; j < 8; j++) w[j] = Bs[k][tx * 8 + j];
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] += a[i] * w[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int m = m0 + ty * 8 + i;
        if (m >= M) break;
        const float sc = inv ? inv[m] : 1.f;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int n = n0 + tx * 8 + j;
            if (n < N) C[(size_t)m * ldc + n] = acc[i][j] * sc;
        }
    }
}

// softmax over the last dim of [rows][cols] in place, scaled first
__global__ void k_softmax_rows(float* __restrict__ S, int rows, int cols, float scale, float* __restrict__ linv,
                               int heads = 1, int ld = 0) {
    const int r = blockIdx.x % rows;
    const int h = blockIdx.x / rows;
    float* row = S + ((size_t)h * (ld ? ld : rows) + r) * cols;
    __shared__ float red[32];
    float mx = -1e30f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) mx = fmaxf(mx, row[i] * scale);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    const int wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if ((threadIdx.x & 31) == 0) red[wid] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = -1e30f;
        for (int i = 0; i < nw; i++) t = fmaxf(t, red[i]);
        red[0] = t;
    }
    __syncthreads();
    const float m = red[0];
    float s = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float e = __expf(row[i] * scale - m);
        row[i] = e;
        s += e;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if ((threadIdx.x & 31) == 0) red[wid] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int i = 0; i < nw; i++) t += red[i];
        if (linv) linv[(size_t)h * ld + r] = 1.f / t;
        red[0] = 1.f / t;
    }
    if (!linv) {
        __syncthreads();
        const float inv = red[0];
        for (int i = threadIdx.x; i < cols; i += blockDim.x) row[i] *= inv;
    }
}

// FP16 score-buffer softmax: each thread keeps its raw columns in registers, reads the row once.
__global__ void k_softmax_rows_cache_h(__half* __restrict__ S, int rows, int cols, float scale,
                                       float* __restrict__ linv, int heads = 1, int ld = 0) {
    const int r = blockIdx.x % rows;
    const int h = blockIdx.x / rows;
    __half* row = S + ((size_t)h * (ld ? ld : rows) + r) * cols;
    __shared__ float red[32];
    float vals[16];
    float mx = -1e30f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int i = threadIdx.x + j * 256;
        if (i < cols) {
            vals[j] = __half2float(row[i]);
            mx = fmaxf(mx, vals[j] * scale);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    const int wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if ((threadIdx.x & 31) == 0) red[wid] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = -1e30f;
        for (int i = 0; i < nw; i++) t = fmaxf(t, red[i]);
        red[0] = t;
    }
    __syncthreads();
    const float m = red[0];
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int i = threadIdx.x + j * 256;
        if (i < cols) {
            const float e = __expf(vals[j] * scale - m);
            row[i] = __float2half(e);
            s += e;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    if ((threadIdx.x & 31) == 0) red[wid] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int i = 0; i < nw; i++) t += red[i];
        if (linv) linv[(size_t)h * ld + r] = 1.f / t;
        red[0] = 1.f / t;
    }
    if (!linv) {
        __syncthreads();
        const float inv = red[0];
        for (int i = threadIdx.x; i < cols; i += blockDim.x) row[i] = __float2half(__half2float(row[i]) * inv);
    }
}

// C[m][n] = (sum_k A[m][k] * V[k][n]) * inv[m]: the PV product with the 72-wide head packed exactly
template <typename AT = float>
__global__ void __launch_bounds__(288) k_pv72(const AT* __restrict__ A, int lda, const float* __restrict__ B,
                                              int ldb, float* __restrict__ C, int ldc, const float* __restrict__ inv,
                                              int M, int N, int K, int za = 0, int zb = 0, int zc = 0,
                                              int lza = 0) {
    constexpr int BM = 128, BK = 16, BW = 72;
    if (blockIdx.z) {
        A += (size_t)blockIdx.z * za;
        B += (size_t)blockIdx.z * zb;
        C += (size_t)blockIdx.z * zc;
        inv += (size_t)blockIdx.z * lza;
    }
    const int tx = threadIdx.x, ty = threadIdx.y;  // 18 x 16
    const int m0 = blockIdx.y * BM;
    __shared__ float As[BK][BM + 4];
    __shared__ float Bs[BK][BW + 4];
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    const int tid = tx + ty * 18;
    const int a_row = tid & 127, a_k = (tid >> 7) * 8;  // first 256 threads: 8 contiguous k, two float4
    auto ldA = [&](int k0, float4& x, float4& y) {
        x = make_float4(0.f, 0.f, 0.f, 0.f);
        y = x;
        if (tid < 256 && m0 + a_row < M) {
            const AT* ar = A + (size_t)(m0 + a_row) * lda + k0 + a_k;
            if constexpr (std::is_same<AT, __half>::value) {
                if (k0 + a_k + 7 < K) {
                    const __half2* h = reinterpret_cast<const __half2*>(ar);
                    const float2 f0 = __half22float2(h[0]);
                    const float2 f1 = __half22float2(h[1]);
                    const float2 f2 = __half22float2(h[2]);
                    const float2 f3 = __half22float2(h[3]);
                    x = make_float4(f0.x, f0.y, f1.x, f1.y);
                    y = make_float4(f2.x, f2.y, f3.x, f3.y);
                } else {
                    float v[8] = {};
                    for (int q = 0; q < 8; ++q) if (k0 + a_k + q < K) v[q] = __half2float(ar[q]);
                    x = make_float4(v[0], v[1], v[2], v[3]);
                    y = make_float4(v[4], v[5], v[6], v[7]);
                }
            } else {
                if (k0 + a_k + 3 < K) x = *(const float4*)ar;
                if (k0 + a_k + 7 < K) y = *(const float4*)(ar + 4);
            }
        }
    };
    auto ldB = [&](int k0, float& x0, float& x1, float& x2, float& x3) {
        float* d[4] = {&x0, &x1, &x2, &x3};
        for (int g = 0; g < 4; g++) {
            const int t = tid + g * 288;
            const int c = t / BW, n = t % BW;
            *d[g] = (k0 + c < K) ? B[(size_t)(k0 + c) * ldb + n] : 0.f;
        }
    };
    float4 pa0, pa1;
    float pb0, pb1, pb2, pb3;
    ldA(0, pa0, pa1);
    ldB(0, pb0, pb1, pb2, pb3);
    if (tid < 256) {
        As[a_k][a_row] = pa0.x; As[a_k + 1][a_row] = pa0.y; As[a_k + 2][a_row] = pa0.z; As[a_k + 3][a_row] = pa0.w;
        As[a_k + 4][a_row] = pa1.x; As[a_k + 5][a_row] = pa1.y; As[a_k + 6][a_row] = pa1.z; As[a_k + 7][a_row] = pa1.w;
    }
    {
        const float* v[4] = {&pb0, &pb1, &pb2, &pb3};
        for (int g = 0; g < 4; g++) {
            const int t = tid + g * 288;
            Bs[t / BW][t % BW] = *v[g];
        }
    }
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kk = min(BK, K - k0);
        const int next = k0 + BK;
        if (next < K) { ldA(next, pa0, pa1); ldB(next, pb0, pb1, pb2, pb3); }
#pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[8], w[4];
#pragma unroll
            for (int i = 0; i < 8; i++) a[i] = As[k][ty * 8 + i];
#pragma unroll
            for (int j = 0; j < 4; j++) w[j] = Bs[k][tx * 4 + j];
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * w[j];
        }
        if (next >= K) break;
        __syncthreads();
        if (tid < 256) {
            As[a_k][a_row] = pa0.x; As[a_k + 1][a_row] = pa0.y; As[a_k + 2][a_row] = pa0.z; As[a_k + 3][a_row] = pa0.w;
            As[a_k + 4][a_row] = pa1.x; As[a_k + 5][a_row] = pa1.y; As[a_k + 6][a_row] = pa1.z; As[a_k + 7][a_row] = pa1.w;
        }
        {
            const float* v[4] = {&pb0, &pb1, &pb2, &pb3};
            for (int g = 0; g < 4; g++) {
                const int t = tid + g * 288;
                Bs[t / BW][t % BW] = *v[g];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int m = m0 + ty * 8 + i;
        if (m >= M) break;
        // inv is indexed by the row inside the query block, which is what `m` already is
        const float s = inv ? inv[m] : 1.f;
#pragma unroll
        for (int j = 0; j < 4; j++) C[(size_t)m * ldc + tx * 4 + j] = acc[i][j] * s;
    }
}

// Same 128x64x16 tiles as k_gemm_nt, but the next tile's global loads are issued into registers before the
// current tile is consumed: the LDS/global latency overlaps the FMAs instead of stalling at __syncthreads.
template <typename WT, typename CT = float>
__global__ void __launch_bounds__(256, 3) k_gemm_q(const float* __restrict__ A, int lda, const WT* __restrict__ W,
                                                int ldw, const float* __restrict__ bias, CT* __restrict__ C,
                                                int ldc, int M, int N, int K, int act, int za = 0, int zb = 0,
                                                int zc = 0) {
    constexpr int BM = 128, BN = 64, BK = 16;
    if (blockIdx.z) {
        A += (size_t)blockIdx.z * za;
        W += (size_t)blockIdx.z * zb;
        C += (size_t)blockIdx.z * zc;
    }
    const int tx = threadIdx.x, ty = threadIdx.y;  // 16 x 16
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    __shared__ float As[BK][BM + 4];
    __shared__ float Ws[BK][BN + 4];
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    const int tid = tx + ty * 16;
    const int a_row = tid & 127, a_k = (tid >> 7) * 8;   // A: two threads per row, 8 k each
    const int w_row = tid >> 2, w_k = (tid & 3) * 4;    // W: four threads per row, coalesced along k
    const int w_col = (w_row & 15) * 4 + (w_row >> 4);  // coalesced stores, aligned shared groups

    auto ld_a = [&](int k0, float4& x, float4& y) {
        const int kk = k0 + a_k;
        x = make_float4(0.f, 0.f, 0.f, 0.f);
        y = x;
        if (m0 + a_row < M) {
            if (kk + 3 < K) x = *(const float4*)(A + (size_t)(m0 + a_row) * lda + kk);
            if (kk + 7 < K) y = *(const float4*)(A + (size_t)(m0 + a_row) * lda + kk + 4);
        }
    };
    auto ld_w = [&](int k0, float4& x) {
        const int kk = k0 + w_k;
        x = make_float4(0.f, 0.f, 0.f, 0.f);
        if (n0 + w_row < N && kk + 3 < K) {
            const WT* w = W + (size_t)(n0 + w_row) * ldw + kk;
            x = make_float4(w2f(w[0]), w2f(w[1]), w2f(w[2]), w2f(w[3]));
        }
    };
    float4 pa0, pa1, pw0;
    ld_a(0, pa0, pa1);
    ld_w(0, pw0);
    As[a_k][a_row] = pa0.x;     As[a_k + 1][a_row] = pa0.y;
    As[a_k + 2][a_row] = pa0.z; As[a_k + 3][a_row] = pa0.w;
    As[a_k + 4][a_row] = pa1.x; As[a_k + 5][a_row] = pa1.y;
    As[a_k + 6][a_row] = pa1.z; As[a_k + 7][a_row] = pa1.w;
    Ws[w_k][w_col] = pw0.x; Ws[w_k + 1][w_col] = pw0.y; Ws[w_k + 2][w_col] = pw0.z; Ws[w_k + 3][w_col] = pw0.w;
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int next = k0 + BK;
        if (next < K) { ld_a(next, pa0, pa1); ld_w(next, pw0); }  // in flight during the compute
#pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[8], w[4];
#pragma unroll
            for (int i = 0; i < 8; i++) a[i] = As[k][ty * 8 + i];
#pragma unroll
            for (int j = 0; j < 4; j++) w[j] = Ws[k][tx * 4 + j];
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * w[j];
        }
        if (next >= K) break;
        __syncthreads();
        As[a_k][a_row] = pa0.x;     As[a_k + 1][a_row] = pa0.y;
        As[a_k + 2][a_row] = pa0.z; As[a_k + 3][a_row] = pa0.w;
        As[a_k + 4][a_row] = pa1.x; As[a_k + 5][a_row] = pa1.y;
        As[a_k + 6][a_row] = pa1.z; As[a_k + 7][a_row] = pa1.w;
        Ws[w_k][w_col] = pw0.x; Ws[w_k + 1][w_col] = pw0.y; Ws[w_k + 2][w_col] = pw0.z; Ws[w_k + 3][w_col] = pw0.w;
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int m = m0 + ty * 8 + i;
        if (m >= M) break;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int n = n0 + tx + 16 * j;
            if (n >= N) continue;
            float v = acc[i][j] + (bias ? bias[n] : 0.f);
            if (act == 1) v = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
            if constexpr (std::is_same<CT, __half>::value) C[(size_t)m * ldc + n] = __float2half(v);
            else C[(size_t)m * ldc + n] = v;
        }
    }
}

// 64x128 tile with an 8x8 register block and 128 threads: 128 FMA per 16 shared loads (4:1) and four
// blocks per SM (12.8 KB of shared each), which the 128x64 variant cannot reach on sm_60
__global__ void __launch_bounds__(128) k_gemm_w(const float* __restrict__ A, int lda, const __half* __restrict__ W,
                                                int ldw, const float* __restrict__ bias, float* __restrict__ C,
                                                int ldc, int M, int N, int K, int act) {
    constexpr int BM = 64, BN = 128, BK = 16;
    const int tx = threadIdx.x, ty = threadIdx.y;  // 16 x 8
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    __shared__ float As[BK][BM + 4];
    __shared__ float Ws[BK][BN + 4];
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.f;
    const int tid = tx + ty * 16;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kk = min(BK, K - k0);
        {
            const int r = tid & 63;           // 64 rows, two threads per row
            const int c4 = (tid >> 6) * 8;    // 0 or 8
#pragma unroll
            for (int g = 0; g < 2; g++) {
                const int c = c4 + g * 4;
                float4 va = make_float4(0.f, 0.f, 0.f, 0.f);
                if (m0 + r < M && k0 + c + 3 < K) va = *(const float4*)(A + (size_t)(m0 + r) * lda + k0 + c);
                else if (m0 + r < M) {
                    float* d = (float*)&va;
                    for (int q = 0; q < 4; q++)
                        if (k0 + c + q < K) d[q] = A[(size_t)(m0 + r) * lda + k0 + c + q];
                }
                As[c][r] = va.x;
                As[c + 1][r] = va.y;
                As[c + 2][r] = va.z;
                As[c + 3][r] = va.w;
            }
        }
        {
            const int r = tid;                // 128 rows, one thread per row
#pragma unroll
            for (int g = 0; g < 4; g++) {
                const int c = g * 4;
                float4 vw = make_float4(0.f, 0.f, 0.f, 0.f);
                if (n0 + r < N && k0 + c + 3 < K) {
                    const __half* w = W + (size_t)(n0 + r) * ldw + k0 + c;
                    vw = make_float4(w2f(w[0]), w2f(w[1]), w2f(w[2]), w2f(w[3]));
                } else if (n0 + r < N) {
                    float* d = (float*)&vw;
                    for (int q = 0; q < 4; q++)
                        if (k0 + c + q < K) d[q] = w2f(W[(size_t)(n0 + r) * ldw + k0 + c + q]);
                }
                Ws[c][r] = vw.x;
                Ws[c + 1][r] = vw.y;
                Ws[c + 2][r] = vw.z;
                Ws[c + 3][r] = vw.w;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[8], w[8];
#pragma unroll
            for (int i = 0; i < 8; i++) a[i] = As[k][ty * 8 + i];
#pragma unroll
            for (int j = 0; j < 8; j++) w[j] = Ws[k][tx * 8 + j];
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] += a[i] * w[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int m = m0 + ty * 8 + i;
        if (m >= M) break;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int n = n0 + tx * 8 + j;
            if (n >= N) continue;
            float v = acc[i][j] + (bias ? bias[n] : 0.f);
            if (act == 1) v = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
            C[(size_t)m * ldc + n] = v;
        }
    }
}

__global__ void k_add_rows(float* __restrict__ x, const float* __restrict__ add, int T, int cols) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)T * cols) x[i] += add[i];
}

__global__ void k_ln(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                     float* __restrict__ y, int T, int cols) {
    const int r = blockIdx.x;
    const float* src = x + (size_t)r * cols;
    __shared__ float red[36];
    float s = 0.f, s2 = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) { s += src[i]; s2 += src[i] * src[i]; }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(0xffffffffu, s, off);
        s2 += __shfl_down_sync(0xffffffffu, s2, off);
    }
    const int wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if ((threadIdx.x & 31) == 0) { red[wid] = s; red[16 + wid] = s2; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float a = 0.f, bb = 0.f;
        for (int i = 0; i < nw; i++) { a += red[i]; bb += red[16 + i]; }
        const float mean = a / cols;
        const float var = bb / cols - mean * mean;
        red[32] = mean;
        red[33] = rsqrtf(var + VEPS);
    }
    __syncthreads();
    const float mean = red[32], inv = red[33];
    float* dst = y + (size_t)r * cols;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) dst[i] = (src[i] - mean) * inv * w[i] + b[i];
}

// 2D M-RoPE (GGML_ROPE_TYPE_VISION): pairs (i, i+d/2); the angle of pair i uses y*theta(i mod d/4) for
// i < d/4 and x*theta(i mod d/4) for i >= d/4, theta(p) = base^(-2p/(d/2))
__global__ void k_rope2d(float* __restrict__ base, int n_pos, int stride, int dh, const int* __restrict__ xs,
                         const int* __restrict__ ys) {
    const int p = blockIdx.x, h = blockIdx.y;
    const int half = dh >> 1, q4 = dh >> 2;
    float* row = base + (size_t)p * stride + h * dh;
    const int x = xs[p], y = ys[p];
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const int pp = i % q4;
        const float theta = powf(10000.f, -2.f * pp / (float)half);
        const float ang = (i < q4 ? (float)y : (float)x) * theta;
        const float c = cosf(ang), s = sinf(ang);
        const float a = row[i], b = row[i + half];
        row[i] = a * c - b * s;
        row[i + half] = a * s + b * c;
    }
}

}  // namespace

// ---------------------------------------------------------------- host side

struct Vision::Impl {
    int device = 0;
    cudaStream_t st = nullptr;
    std::vector<__half> w_h;
    std::vector<float> wf_h;  // the patch kernel, kept f32
    std::vector<float> b_h;
    __half* dW = nullptr;
    float* dWf = nullptr;
    float* dB = nullptr;
    struct LW { size_t qkv, wo, up, down; } lw[N_LAYER];
    struct LB { size_t qkv, o, up, down, ln1w, ln1b, ln2w, ln2b; } lb[N_LAYER];
    size_t w_mm0 = 0, w_mm2 = 0;
    size_t b_patch = 0, b_lnpost_w = 0, b_lnpost_b = 0, b_mm0 = 0, b_mm2 = 0;
    std::vector<float> pos_emb;
    int side = 0;
    int cap = 0;
    float *d_pat = nullptr, *d_act = nullptr, *d_qkv = nullptr, *d_up = nullptr, *d_tmp = nullptr, *d_att = nullptr,
          *d_out = nullptr, *d_pos = nullptr, *d_img = nullptr;
    size_t img_cap = 0;
    float* d_sc = nullptr;
    size_t sc_cap = 0;
    __half* d_sch = nullptr;
    size_t sch_cap = 0;
    float* d_linv = nullptr;
    size_t linv_cap = 0;
    int *d_xs = nullptr, *d_ys = nullptr;
};

static void pos_rows(const std::vector<float>& pos, int side, int npx, int npy, std::vector<float>& out, const int* xs,
                     const int* ys, int n_pos) {
    out.resize((size_t)n_pos * N_EMBD);
    const bool id = (npx == side && npy == side);
    for (int p = 0; p < n_pos; p++) {
        const int x = xs[p], y = ys[p];
        float* dst = out.data() + (size_t)p * N_EMBD;
        if (id) {
            memcpy(dst, pos.data() + (size_t)(x + side * y) * N_EMBD, sizeof(float) * N_EMBD);
            continue;
        }
        const float fx = (npx > 1) ? (float)x * (side - 1) / (npx - 1) : 0.f;
        const float fy = (npy > 1) ? (float)y * (side - 1) / (npy - 1) : 0.f;
        const int x0 = (int)fx, y0 = (int)fy;
        const int x1 = std::min(x0 + 1, side - 1), y1 = std::min(y0 + 1, side - 1);
        const float ax = fx - x0, ay = fy - y0;
        const float* p00 = pos.data() + (size_t)(x0 + side * y0) * N_EMBD;
        const float* p10 = pos.data() + (size_t)(x1 + side * y0) * N_EMBD;
        const float* p01 = pos.data() + (size_t)(x0 + side * y1) * N_EMBD;
        const float* p11 = pos.data() + (size_t)(x1 + side * y1) * N_EMBD;
        for (int c = 0; c < N_EMBD; c++) {
            const float a = p00[c] + (p10[c] - p00[c]) * ax;
            const float b = p01[c] + (p11[c] - p01[c]) * ax;
            dst[c] = a + (b - a) * ay;
        }
    }
}

Vision::Vision(const std::string& mmproj, int device) : im(new Impl) {
    Impl& I = *im;
    I.device = device;
    CK(cudaSetDevice(device));
    CK(cudaStreamCreateWithFlags(&I.st, cudaStreamNonBlocking));

    GGUF g(mmproj);
    if (!g.has("clip.projector_type")) throw std::runtime_error("not a vision projector: " + mmproj);
    const std::string pt = g.kv("clip.projector_type")->str;
    if (pt != "qwen3vl_merger") throw std::runtime_error("unsupported projector_type: " + pt);
    if ((int)g.get_int("clip.vision.block_count") != N_LAYER || (int)g.get_int("clip.vision.embedding_length") != N_EMBD)
        throw std::runtime_error("unexpected vision hparams in " + mmproj);

    auto as_f32 = [&](const std::string& name) {
        const GTensor& t = g.need(name);
        std::vector<float> v(t.nelem());
        if (t.type == 0) {
            memcpy(v.data(), t.data, v.size() * 4);
        } else if (t.type == 1) {
            const __half* h = (const __half*)t.data;
            for (size_t i = 0; i < v.size(); i++) v[i] = __half2float(h[i]);
        } else {
            throw std::runtime_error("unsupported tensor type for " + name);
        }
        return v;
    };
    auto add_w = [&](const std::string& name) {
        const GTensor& t = g.need(name);
        const size_t n = (size_t)t.nelem();
        const size_t off = I.w_h.size();
        I.w_h.resize(off + n);
        if (t.type == 1) {
            memcpy(I.w_h.data() + off, t.data, n * 2);
        } else {
            const float* f = (const float*)t.data;
            for (size_t i = 0; i < n; i++) I.w_h[off + i] = __float2half(f[i]);
        }
        return off;
    };
    auto add_b = [&](std::vector<float> v) {
        const size_t off = I.b_h.size();
        I.b_h.insert(I.b_h.end(), v.begin(), v.end());
        return off;
    };
    {
        const std::vector<float> a = as_f32("v.patch_embd.weight");
        const std::vector<float> b = as_f32("v.patch_embd.weight.1");
        I.wf_h.resize(a.size());
        for (size_t i = 0; i < a.size(); i++) I.wf_h[i] = a[i] + b[i];
        I.b_patch = add_b(as_f32("v.patch_embd.bias"));
    }
    for (int l = 0; l < N_LAYER; l++) {
        auto& W = I.lw[l];
        W.qkv = add_w(fmt("v.blk.%d.attn_qkv.weight", l));
        W.wo = add_w(fmt("v.blk.%d.attn_out.weight", l));
        W.up = add_w(fmt("v.blk.%d.ffn_up.weight", l));
        W.down = add_w(fmt("v.blk.%d.ffn_down.weight", l));
        auto& B = I.lb[l];
        B.qkv = add_b(as_f32(fmt("v.blk.%d.attn_qkv.bias", l)));
        B.o = add_b(as_f32(fmt("v.blk.%d.attn_out.bias", l)));
        B.up = add_b(as_f32(fmt("v.blk.%d.ffn_up.bias", l)));
        B.down = add_b(as_f32(fmt("v.blk.%d.ffn_down.bias", l)));
        B.ln1w = add_b(as_f32(fmt("v.blk.%d.ln1.weight", l)));
        B.ln1b = add_b(as_f32(fmt("v.blk.%d.ln1.bias", l)));
        B.ln2w = add_b(as_f32(fmt("v.blk.%d.ln2.weight", l)));
        B.ln2b = add_b(as_f32(fmt("v.blk.%d.ln2.bias", l)));
    }
    I.w_mm0 = add_w("mm.0.weight");
    I.w_mm2 = add_w("mm.2.weight");
    I.b_mm0 = add_b(as_f32("mm.0.bias"));
    I.b_mm2 = add_b(as_f32("mm.2.bias"));
    I.b_lnpost_w = add_b(as_f32("v.post_ln.weight"));
    I.b_lnpost_b = add_b(as_f32("v.post_ln.bias"));
    I.pos_emb = as_f32("v.position_embd.weight");
    I.side = (int)lroundf(sqrtf((float)(I.pos_emb.size() / N_EMBD)));
    if ((size_t)I.side * I.side * N_EMBD != I.pos_emb.size()) throw std::runtime_error("bad position embedding");

    CK(cudaMalloc(&I.dW, I.w_h.size() * 2));
    CK(cudaMemcpyAsync(I.dW, I.w_h.data(), I.w_h.size() * 2, cudaMemcpyHostToDevice, I.st));
    CK(cudaMalloc(&I.dWf, I.wf_h.size() * 4));
    CK(cudaMemcpyAsync(I.dWf, I.wf_h.data(), I.wf_h.size() * 4, cudaMemcpyHostToDevice, I.st));
    CK(cudaMalloc(&I.dB, I.b_h.size() * 4));
    CK(cudaMemcpyAsync(I.dB, I.b_h.data(), I.b_h.size() * 4, cudaMemcpyHostToDevice, I.st));
    CK(cudaStreamSynchronize(I.st));
    std::vector<__half>().swap(I.w_h);
    std::vector<float>().swap(I.wf_h);
    std::vector<float>().swap(I.b_h);
}

Vision::~Vision() {
    if (!im) return;
    Impl& I = *im;
    cudaSetDevice(I.device);
    if (I.st) cudaStreamDestroy(I.st);
#define VF(p) if (I.p) cudaFree(I.p)
    VF(dW); VF(dWf); VF(dB); VF(d_pat); VF(d_act); VF(d_qkv); VF(d_up); VF(d_tmp); VF(d_att); VF(d_out);
    VF(d_pos); VF(d_img); VF(d_xs); VF(d_ys); VF(d_sc); VF(d_sch); VF(d_linv);
#undef VF
}

int Vision::n_tokens(int nx, int ny) const { return (nx / PATCH) * (ny / PATCH) / 4; }
int Vision::n_embd() const { return 2048; }

void Vision::encode(const float* planar, int nx, int ny, float* rows) {
    Impl& I = *im;
    CK(cudaSetDevice(I.device));
    const int npx = nx / PATCH, npy = ny / PATCH;
    const int n_pos = npx * npy;
    const int n_tok = n_pos / 4;
    if (nx % 32 || ny % 32) throw std::runtime_error("vision: image sides must be multiples of 32");
    if (n_pos > I.cap) {
#define VF(p) if (I.p) { cudaFree(I.p); I.p = nullptr; }
        VF(d_pat); VF(d_act); VF(d_qkv); VF(d_up); VF(d_tmp); VF(d_att); VF(d_out); VF(d_pos); VF(d_xs); VF(d_ys);
#undef VF
        I.cap = n_pos;
        CK(cudaMalloc(&I.d_pat, (size_t)n_pos * 768 * 4));
        CK(cudaMalloc(&I.d_act, (size_t)n_pos * N_EMBD * 4));
        CK(cudaMalloc(&I.d_qkv, (size_t)n_pos * 3 * N_EMBD * 4));
        CK(cudaMalloc(&I.d_up, (size_t)n_pos * N_FF * 4));
        CK(cudaMalloc(&I.d_tmp, (size_t)n_pos * N_EMBD * 4));
        CK(cudaMalloc(&I.d_att, (size_t)n_pos * N_EMBD * 4));
        CK(cudaMalloc(&I.d_out, (size_t)n_tok * 2048 * 4 < (size_t)n_pos * N_EMBD * 4 ? (size_t)n_pos * N_EMBD * 4
                                                                                    : (size_t)n_tok * 2048 * 4));
        CK(cudaMalloc(&I.d_pos, (size_t)n_pos * N_EMBD * 4));
        CK(cudaMalloc(&I.d_xs, (size_t)n_pos * 4));
        CK(cudaMalloc(&I.d_ys, (size_t)n_pos * 4));
    }
    std::vector<int> xs(n_pos), ys(n_pos);
    for (int p = 0; p < n_pos; p++) {
        const int q = p & 3, blk = p >> 2;
        const int i = blk % (npx >> 1), z = blk / (npx >> 1);
        xs[p] = (i << 1) + (q & 1);
        ys[p] = (z << 1) + (q >> 1);
    }
    CK(cudaMemcpyAsync(I.d_xs, xs.data(), (size_t)n_pos * 4, cudaMemcpyHostToDevice, I.st));
    CK(cudaMemcpyAsync(I.d_ys, ys.data(), (size_t)n_pos * 4, cudaMemcpyHostToDevice, I.st));
    std::vector<float> pr;
    pos_rows(I.pos_emb, I.side, npx, npy, pr, xs.data(), ys.data(), n_pos);
    CK(cudaMemcpyAsync(I.d_pos, pr.data(), (size_t)n_pos * N_EMBD * 4, cudaMemcpyHostToDevice, I.st));
    const size_t img_bytes = (size_t)3 * nx * ny * 4;
    if (img_bytes > I.img_cap) {
        if (I.d_img) cudaFree(I.d_img);
        CK(cudaMalloc(&I.d_img, img_bytes));
        I.img_cap = img_bytes;
    }
    CK(cudaMemcpyAsync(I.d_img, planar, img_bytes, cudaMemcpyHostToDevice, I.st));

    const dim3 t16(16, 16);
    // SOLO_VBN: 128 (8 columns per thread) or 64 (4, more blocks per SM); measured on the 768x768 image
    static const int vbn = env_int("SOLO_VBN", 64);  // measured: 64 (4 columns/thread) beats 128 on the 768x768 image
    static const int vbk = env_int("SOLO_VBK", 16);  // k tile; 32 loads more per sync but needs more shared memory
    // SOLO_VG2: 64x128 tile with an 8x8 register block. Measured slower (qkv 88.6 vs 85.9, ffn 229.7 vs 214.0 ms
    // on the 768x768 image): the 4:1 FMA/LDS ratio does not pay for the doubled weight traffic. Off by default.
    static const int vq = env_int("SOLO_VQ", 1);
    static const int vg2 = env_int("SOLO_VG2", 0);
    auto gemm_h = [&](size_t w_off, const float* A, size_t b_off, float* C, int M, int N, int K, int act) {
        if (vq) {
            const dim3 gr((N + 63) / 64, (M + 127) / 128);
            k_gemm_q<__half><<<gr, t16, 0, I.st>>>(A, K, I.dW + w_off, K, I.dB + b_off, C, N, M, N, K, act);
            return;
        }
        if (vg2) {
            const dim3 gr((N + 127) / 128, (M + 63) / 64);
            const dim3 t128(16, 8);
            k_gemm_w<<<gr, t128, 0, I.st>>>(A, K, I.dW + w_off, K, I.dB + b_off, C, N, M, N, K, act);
            return;
        }
        if (vbn == 64) {
            const dim3 gr((N + 63) / 64, (M + 127) / 128);
            if (vbk == 32)
                k_gemm_nt<__half, 32, 4><<<gr, t16, 0, I.st>>>(A, K, I.dW + w_off, K, I.dB + b_off, C, N, M, N, K, act);
            else
                k_gemm_nt<__half, 16, 4><<<gr, t16, 0, I.st>>>(A, K, I.dW + w_off, K, I.dB + b_off, C, N, M, N, K, act);
        } else {
            const dim3 gr((N + 127) / 128, (M + 127) / 128);
            k_gemm_nt<__half, 16, 8><<<gr, t16, 0, I.st>>>(A, K, I.dW + w_off, K, I.dB + b_off, C, N, M, N, K, act);
        }
    };
    auto gemm_f = [&](const float* W, const float* A, size_t b_off, float* C, int M, int N, int K) {
        const dim3 gr((N + 127) / 128, (M + 127) / 128);
        k_gemm_nt<float, 16, 8><<<gr, t16, 0, I.st>>>(A, K, W, K, I.dB + b_off, C, N, M, N, K, 0);
    };
    // SOLO_VTIME=1: per-phase milliseconds (synchronises between phases; for profiling only)
    const bool vt = env_int("SOLO_VTIME", 0) != 0;
    static double acc[8] = {};
    const int NPH = 8;
    cudaEvent_t evs[NPH], eve[NPH];
    if (vt) for (int i = 0; i < NPH; i++) { cudaEventCreate(&evs[i]); cudaEventCreate(&eve[i]); }
    auto t0 = [&](int slot) { if (vt) cudaEventRecord(evs[slot], I.st); };
    auto t1 = [&](int slot) {
        if (!vt) return;
        cudaEventRecord(eve[slot], I.st);
        cudaEventSynchronize(eve[slot]);
        float ms = 0;
        cudaEventElapsedTime(&ms, evs[slot], eve[slot]);
        acc[slot] += ms;
    };
    const int ada = 256;
    auto add_into = [&](float* dst, const float* src, int T) {
        k_add_rows<<<(T * N_EMBD + ada - 1) / ada, ada, 0, I.st>>>(dst, src, T, N_EMBD);
    };

    t0(0);
    k_patchify<<<n_pos, 256, 0, I.st>>>(I.d_img, I.d_pat, nx, ny, npx);
    gemm_f(I.dWf, I.d_pat, I.b_patch, I.d_act, n_pos, N_EMBD, 768);
    k_add_rows<<<(n_pos * N_EMBD + ada - 1) / ada, ada, 0, I.st>>>(I.d_act, I.d_pos, n_pos, N_EMBD);
    t1(0);

    const dim3 rope_gr(n_pos, N_HEAD);
    // full attention: S_h = Q_h K_h^T (tiled gemm), softmax per row, O_h = S_h V_h; the 16 heads are the grid z
    // query block: keeps the score buffer near 192 MB whatever the image size
    const bool half_sc = env_int("SOLO_VSCORE_HALF", 1) && vq;
    int qb = std::min(n_pos, half_sc ? 2560 : 1280);
    while (qb > 128 && (size_t)N_HEAD * qb * n_pos * (half_sc ? 2 : 4) > (192u << 20))
        qb = (qb / 2 + 127) / 128 * 128;
    if (!I.d_linv || I.linv_cap < (size_t)N_HEAD * qb) {
        if (I.d_linv) cudaFree(I.d_linv);
        I.linv_cap = (size_t)N_HEAD * qb;
        CK(cudaMalloc(&I.d_linv, I.linv_cap * 4));
    }
    if (half_sc) {
        if (!I.d_sch || I.sch_cap < (size_t)N_HEAD * qb * n_pos) {
            if (I.d_sch) cudaFree(I.d_sch);
            I.sch_cap = (size_t)N_HEAD * qb * n_pos;
            CK(cudaMalloc(&I.d_sch, I.sch_cap * 2));
        }
    } else if (!I.d_sc || I.sc_cap < (size_t)N_HEAD * qb * n_pos) {
        if (I.d_sc) cudaFree(I.d_sc);
        I.sc_cap = (size_t)N_HEAD * qb * n_pos;
        CK(cudaMalloc(&I.d_sc, I.sc_cap * 4));
    }
    const float ascale = 1.0f / sqrtf((float)D_HEAD);
    static const int vpv = env_int("SOLO_VPV", 1);  // 1: the 72-wide PV kernel (measured slower than k_gemm_nn + scale)
    for (int l = 0; l < N_LAYER; l++) {
        const auto& W = I.lw[l];
        const auto& B = I.lb[l];
        t0(1);
        k_ln<<<n_pos, 256, 0, I.st>>>(I.d_act, I.dB + B.ln1w, I.dB + B.ln1b, I.d_tmp, n_pos, N_EMBD);
        gemm_h(W.qkv, I.d_tmp, B.qkv, I.d_qkv, n_pos, 3 * N_EMBD, N_EMBD, 0);
        t1(1);
        t0(2);
        k_rope2d<<<rope_gr, 72, 0, I.st>>>(I.d_qkv, n_pos, 3 * N_EMBD, D_HEAD, I.d_xs, I.d_ys);
        k_rope2d<<<rope_gr, 72, 0, I.st>>>(I.d_qkv + N_EMBD, n_pos, 3 * N_EMBD, D_HEAD, I.d_xs, I.d_ys);
        for (int q0 = 0; q0 < n_pos; q0 += qb) {
            const int nq = std::min(qb, n_pos - q0);
            t0(5);
            if (vq) {
                const dim3 gs((n_pos + 63) / 64, (nq + 127) / 128, N_HEAD);
                if (half_sc)
                    k_gemm_q<float, __half><<<gs, t16, 0, I.st>>>(I.d_qkv + (size_t)q0 * 3 * N_EMBD, 3 * N_EMBD,
                                                                  I.d_qkv + N_EMBD, 3 * N_EMBD, nullptr, I.d_sch,
                                                                  n_pos, nq, n_pos, D_HEAD, 0, D_HEAD, D_HEAD,
                                                                  qb * n_pos);
                else
                    k_gemm_q<float><<<gs, t16, 0, I.st>>>(I.d_qkv + (size_t)q0 * 3 * N_EMBD, 3 * N_EMBD, I.d_qkv + N_EMBD,
                                                          3 * N_EMBD, nullptr, I.d_sc, n_pos, nq, n_pos, D_HEAD, 0,
                                                          D_HEAD, D_HEAD, qb * n_pos);
            } else if (vbn == 64) {
                const dim3 gs((n_pos + 63) / 64, (nq + 127) / 128, N_HEAD);
                k_gemm_nt<float, 16, 4><<<gs, t16, 0, I.st>>>(I.d_qkv + (size_t)q0 * 3 * N_EMBD, 3 * N_EMBD,
                                                              I.d_qkv + N_EMBD, 3 * N_EMBD, nullptr, I.d_sc, n_pos, nq,
                                                              n_pos, D_HEAD, 0, D_HEAD, D_HEAD, qb * n_pos);
            } else {
                const dim3 gs((n_pos + 127) / 128, (nq + 127) / 128, N_HEAD);
                k_gemm_nt<float, 16, 8><<<gs, t16, 0, I.st>>>(I.d_qkv + (size_t)q0 * 3 * N_EMBD, 3 * N_EMBD,
                                                              I.d_qkv + N_EMBD, 3 * N_EMBD, nullptr, I.d_sc, n_pos, nq,
                                                              n_pos, D_HEAD, 0, D_HEAD, D_HEAD, qb * n_pos);
            }
            t1(5);
            t0(6);
            if (half_sc)
                k_softmax_rows_cache_h<<<nq * N_HEAD, 256, 0, I.st>>>(I.d_sch, nq, n_pos, ascale, I.d_linv, N_HEAD, qb);
            else
                k_softmax_rows<<<nq * N_HEAD, 256, 0, I.st>>>(I.d_sc, nq, n_pos, ascale, I.d_linv, N_HEAD, qb);
            t1(6);
            t0(7);
            const dim3 go(1, (nq + 127) / 128, N_HEAD);
            if (half_sc) {
                const dim3 t18(18, 16);
                k_pv72<__half><<<go, t18, 0, I.st>>>(I.d_sch, n_pos, I.d_qkv + 2 * N_EMBD, 3 * N_EMBD,
                                                     I.d_att + (size_t)q0 * N_EMBD, N_EMBD, I.d_linv, nq, D_HEAD, n_pos,
                                                     qb * n_pos, D_HEAD, D_HEAD, qb);
            } else if (vpv) {
                const dim3 t18(18, 16);
                k_pv72<float><<<go, t18, 0, I.st>>>(I.d_sc, n_pos, I.d_qkv + 2 * N_EMBD, 3 * N_EMBD,
                                                    I.d_att + (size_t)q0 * N_EMBD, N_EMBD, I.d_linv, nq, D_HEAD, n_pos,
                                                    qb * n_pos, D_HEAD, D_HEAD, qb);
            } else {
                k_gemm_nn<16><<<go, t16, 0, I.st>>>(I.d_sc, n_pos, I.d_qkv + 2 * N_EMBD, 3 * N_EMBD,
                                                    I.d_att + (size_t)q0 * N_EMBD, N_EMBD, nq, D_HEAD, n_pos,
                                                    qb * n_pos, D_HEAD, D_HEAD, I.d_linv, qb);
            }
            t1(7);
        }
        gemm_h(W.wo, I.d_att, B.o, I.d_tmp, n_pos, N_EMBD, N_EMBD, 0);
        add_into(I.d_act, I.d_tmp, n_pos);
        t1(2);
        t0(3);
        k_ln<<<n_pos, 256, 0, I.st>>>(I.d_act, I.dB + B.ln2w, I.dB + B.ln2b, I.d_tmp, n_pos, N_EMBD);
        gemm_h(W.up, I.d_tmp, B.up, I.d_up, n_pos, N_FF, N_EMBD, 1);
        gemm_h(W.down, I.d_up, B.down, I.d_tmp, n_pos, N_EMBD, N_FF, 0);
        add_into(I.d_act, I.d_tmp, n_pos);
        t1(3);
    }
    t0(4);
    k_ln<<<n_pos, 256, 0, I.st>>>(I.d_act, I.dB + I.b_lnpost_w, I.dB + I.b_lnpost_b, I.d_tmp, n_pos, N_EMBD);
    // merger: 4 consecutive rows (block-major) are already the 4608-wide token
    gemm_h(I.w_mm0, I.d_tmp, I.b_mm0, I.d_att, n_tok, 4608, 4608, 1);
    gemm_h(I.w_mm2, I.d_att, I.b_mm2, I.d_out, n_tok, 2048, 4608, 0);
    t1(4);
    if (vt) {
        fprintf(stderr, "vt: patch %.1f qkv %.1f attn+out %.1f ffn %.1f merger %.1f | qk %.1f softmax %.1f pv %.1f ms\n",
                acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]);
        for (int i = 0; i < NPH; i++) acc[i] = 0;
        for (int i = 0; i < NPH; i++) { cudaEventDestroy(evs[i]); cudaEventDestroy(eve[i]); }
    }
    CK(cudaMemcpyAsync(rows, I.d_out, (size_t)n_tok * 2048 * 4, cudaMemcpyDeviceToHost, I.st));
    CK(cudaStreamSynchronize(I.st));
}

}  // namespace solo
