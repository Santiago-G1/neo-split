// Project Neo: kernels for everything but the weight products. The math follows llama.cpp's qwen4exp graph
// (src/models/qwen4exp.cpp, delta-net-base.cpp, ggml ops; MIT, commit d264076); comments name the graph step.
#include "ops.h"
#include "mem.h"
#include "gemm.h"
#include "scratch.h"
#include "dequant.cuh"
#include "dot.cuh"
#include "ls.cuh"
#include "util.h"
#include "q8l.cuh"
#include "hctail.cuh"
#include "hctail_t1.cuh"

#include <cfloat>
#include <vector>

namespace solo {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// sum over the block (blockDim.x a multiple of 32, <= 1024); every thread gets the result
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    v = lane < nw ? sh[lane] : 0.f;
    return warp_sum(v);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// ---------------------------------------------------------------- hyper-connections

__global__ void k_hc_init(const float* __restrict__ x0, float* __restrict__ res, int n_embd, int hc) {
    const int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_embd; i += gridDim.x * blockDim.x) {
        const float v = x0[(size_t)t * n_embd + i];
        for (int s = 0; s < hc; ++s) res[((size_t)t * hc + s) * n_embd + i] = v;
    }
}

// grouped RMSNorm over each stream, times the [n_embd, hc] gamma (build_hc_mix: hc_norm)
__global__ void k_hc_norm(const float* __restrict__ res, const float* __restrict__ w, float* __restrict__ xn,
                          int n_embd, float eps) {
    const int ts = blockIdx.x;  // t*hc + s
    const int hc = gridDim.y;   // unused (kept 1)
    (void)hc;
    const float* x = res + (size_t)ts * n_embd;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss);
    const float scale = rsqrtf(ss / n_embd + eps);
    const int s = ts % 4;
    const float* ws = w + (size_t)s * n_embd;
    float* o = xn + (size_t)ts * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) o[i] = (x[i] * scale) * ws[i];
}

// lo = silu(li[:n_lo] / hc), inject = li[n_lo:n_lo+hc] / hc
__global__ void k_hc_lo(const float* __restrict__ li, int ld, int n_lo, int hc, int has_inject, float* __restrict__ lo,
                        float* __restrict__ inject) {
    const int t = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const float inv = 1.0f / (float)hc;
    if (j < n_lo) {
        lo[(size_t)t * n_lo + j] = silu(li[(size_t)t * ld + j] * inv);
    } else if (has_inject && j < n_lo + hc) {
        inject[(size_t)t * hc + (j - n_lo)] = li[(size_t)t * ld + j] * inv;
    }
}

// mixed = mean over streams of xn * sigmoid(gate)
__global__ void k_hc_mix(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ mixed,
                         int n_embd, int hc) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const size_t b = (size_t)t * hc * n_embd + i;
    float acc = xn[b] * sigm(gate[b]);
    for (int s = 1; s < hc; ++s) acc += xn[b + s * n_embd] * sigm(gate[b + s * n_embd]);
    mixed[(size_t)t * n_embd + i] = acc * (1.0f / (float)hc);
}

// res[s] += out * 2*sigmoid(inject[s]) (build_hc_combine)
__global__ void k_hc_post(float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ inject,
                          int n_embd, int hc) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const float o = out[(size_t)t * n_embd + i];
    for (int s = 0; s < hc; ++s) {
        const float w = sigm(inject[t * hc + s]) * 2.0f;
        res[((size_t)t * hc + s) * n_embd + i] += o * w;
    }
}

// hc_post then hc_norm of the same residual in one launch (decode chain): block (t, s) updates stream s of token t
// and normalizes it. Same expressions and the same 512-thread block sum as k_hc_post + k_hc_norm: bit-identical.
__global__ void __launch_bounds__(512) k_hc_post_norm(float* __restrict__ res, const float* __restrict__ out,
                                                      const float* __restrict__ inject, const float* __restrict__ w,
                                                      float* __restrict__ xn, int n_embd, float eps) {
    const int ts = blockIdx.x, t = ts / 4, s = ts % 4;
    float* x = res + (size_t)ts * n_embd;
    const float* ot = out + (size_t)t * n_embd;
    const float wi = sigm(inject[t * 4 + s]) * 2.0f;
    constexpr int PT = 8;  // n_embd <= 512 * PT
    float v[PT];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < PT; ++k) {
        const int i = threadIdx.x + 512 * k;
        if (i < n_embd) {
            v[k] = x[i] + ot[i] * wi;
            x[i] = v[k];
            ss += v[k] * v[k];
        }
    }
    ss = block_sum(ss);
    const float scale = rsqrtf(ss / n_embd + eps);
    const float* ws = w + (size_t)s * n_embd;
    float* o = xn + (size_t)ts * n_embd;
#pragma unroll
    for (int k = 0; k < PT; ++k) {
        const int i = threadIdx.x + 512 * k;
        if (i < n_embd) o[i] = (v[k] * scale) * ws[i];
    }
}

// ---------------------------------------------------------------- gated delta net

// causal depthwise conv over [state(3) | x(T)] per channel, then silu; the state keeps the last 3 inputs
__global__ void k_gdn_conv(const float* __restrict__ x, int ld, float* __restrict__ st, const float* __restrict__ w,
                           float* __restrict__ out, int T, int C, int commit) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float s0 = st[c], s1 = st[C + c], s2 = st[2 * C + c];
    for (int t = 0; t < T; ++t) {
        const float xt = x[(size_t)t * ld + c];
        float a = 0.f;
        a += s0 * w0;
        a += s1 * w1;
        a += s2 * w2;
        a += xt * w3;
        out[(size_t)t * C + c] = silu(a);
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
    if (!commit) return;
    st[c] = s0;
    st[C + c] = s1;
    st[2 * C + c] = s2;
}

__global__ void k_gdn_gates(const float* __restrict__ ba, const float* __restrict__ dt, const float* __restrict__ a,
                            float* __restrict__ beta, float* __restrict__ g, int nvh) {
    const int t = blockIdx.x;
    const int h = threadIdx.x;
    if (h >= nvh) return;
    beta[t * nvh + h] = sigm(ba[t * 2 * nvh + h]);
    g[t * nvh + h] = softplus(ba[t * 2 * nvh + nvh + h] + dt[h]) * a[h];
}

// One warp per (value head, 32 state columns). Lane j keeps column j of S (S[i][j], i = 0..127) in registers.
// Per token: S *= exp(g); delta = (v - S^T k) * beta; S += k delta^T; o = S^T q / sqrt(128).
// q and k are L2-normalized as build_gdn_l2_norm: rms_norm(x, eps/n) / sqrt(n). Value head h reads key head h % nkh.
constexpr int SD = 128;
__global__ void __launch_bounds__(32) k_gdn_delta(const float* __restrict__ qkv, float* __restrict__ state,
                                                  const float* __restrict__ beta, const float* __restrict__ g,
                                                  float* __restrict__ out, int T, int nkh, int nvh, float eps,
                                                  int commit) {
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    const int j = blockIdx.y * 32 + lane;
    const int kh = h % nkh;
    const int C = 2 * nkh * SD + nvh * SD;
    float* S = state + (size_t)h * SD * SD;
    float s[SD];
#pragma unroll
    for (int i = 0; i < SD; ++i) s[i] = S[i * SD + j];
    __shared__ float kq[2][SD];
    const float scale = 1.0f / sqrtf((float)SD);
    for (int t = 0; t < T; ++t) {
        const float* row = qkv + (size_t)t * C;
        float qv[4], kv[4];
        float sq = 0.f, sk = 0.f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            qv[r] = row[kh * SD + lane + 32 * r];
            kv[r] = row[nkh * SD + kh * SD + lane + 32 * r];
            sq += qv[r] * qv[r];
            sk += kv[r] * kv[r];
        }
        sq = warp_sum(sq);
        sk = warp_sum(sk);
        const float rq = rsqrtf(sq / SD + eps / SD) * (1.0f / sqrtf((float)SD));
        const float rk = rsqrtf(sk / SD + eps / SD) * (1.0f / sqrtf((float)SD));
        __syncwarp();
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            kq[0][lane + 32 * r] = (kv[r] * rsqrtf(sk / SD + eps / SD)) * (1.0f / sqrtf((float)SD));
            kq[1][lane + 32 * r] = (qv[r] * rsqrtf(sq / SD + eps / SD)) * (1.0f / sqrtf((float)SD));
        }
        (void)rq;
        (void)rk;
        __syncwarp();
        const float vj = row[2 * nkh * SD + h * SD + j];
        const float b = beta[t * nvh + h];
        const float eg = expf(g[t * nvh + h]);
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < SD; ++i) {
            s[i] *= eg;
            sum += s[i] * kq[0][i];
        }
        const float delta = (vj - sum) * b;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < SD; ++i) {
            s[i] += kq[0][i] * delta;
            o += s[i] * kq[1][i];
        }
        out[(size_t)t * nvh * SD + h * SD + j] = o * scale;
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < SD; ++i)
        if (commit) S[i * SD + j] = s[i];
}

// Prompt GDN (SOLO_GDN2, default on for windows of 17+ tokens), in two kernels:
// k_gdn_qk: the L2-normalized q and k of every (token, key head), exactly as k_gdn_delta computes them;
// k_gdn_delta2: one warp per (value head, 8 state columns); lane l keeps rows l + 32 r (r < 4) of the 8 columns, so a
// value head's state is spread over 16 warps (512 warps in all instead of 128). Per token: S *= exp(g), the column
// dots S^T k and S^T q are summed over the lanes by a halving butterfly (9 shuffles for 8 columns). Same products as
// k_gdn_delta; the 128-term sums are regrouped (fp32).
__global__ void __launch_bounds__(32) k_gdn_qk(const float* __restrict__ qkv, float* __restrict__ kn,
                                               float* __restrict__ qn, int nkh, int nvh, float eps) {
    const int t = blockIdx.x, kh = blockIdx.y, lane = threadIdx.x;
    const int C = 2 * nkh * SD + nvh * SD;
    const float* row = qkv + (size_t)t * C;
    float qv[4], kv[4];
    float sq = 0.f, sk = 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        qv[r] = row[kh * SD + lane + 32 * r];
        kv[r] = row[nkh * SD + kh * SD + lane + 32 * r];
        sq += qv[r] * qv[r];
        sk += kv[r] * kv[r];
    }
    sq = warp_sum(sq);
    sk = warp_sum(sk);
    float* ko = kn + ((size_t)t * nkh + kh) * SD;
    float* qo = qn + ((size_t)t * nkh + kh) * SD;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        ko[lane + 32 * r] = (kv[r] * rsqrtf(sk / SD + eps / SD)) * (1.0f / sqrtf((float)SD));
        qo[lane + 32 * r] = (qv[r] * rsqrtf(sq / SD + eps / SD)) * (1.0f / sqrtf((float)SD));
    }
}
// sum of v[c] (c < 8) over the 32 lanes; returns the full sum of column (lane >> 2) & 7 (halving butterfly)
__device__ __forceinline__ float gdn_red8(float (&v)[8], int lane) {
    float a[4], b[2];
    const bool h16 = lane & 16, h8 = lane & 8, h4 = lane & 4;
#pragma unroll
    for (int c = 0; c < 4; ++c) {  // lanes with bit 4 set keep columns 4..7
        const float send = h16 ? v[c] : v[c + 4];
        a[c] = (h16 ? v[c + 4] : v[c]) + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const float send = h8 ? a[c] : a[c + 2];
        b[c] = (h8 ? a[c + 2] : a[c]) + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    const float send = h4 ? b[0] : b[1];
    float s = (h4 ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, send, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    return s;  // column 4 (lane>>4) + 2 ((lane>>3)&1) + ((lane>>2)&1)
}
__global__ void __launch_bounds__(32) k_gdn_delta2(const float* __restrict__ qkv, const float* __restrict__ kn,
                                                   const float* __restrict__ qn, float* __restrict__ state,
                                                   const float* __restrict__ beta, const float* __restrict__ g,
                                                   float* __restrict__ out, int T, int nkh, int nvh, int commit) {
    const int h = blockIdx.x, j0 = blockIdx.y * 8, lane = threadIdx.x;
    const int kh = h % nkh;
    const int C = 2 * nkh * SD + nvh * SD;
    const int mc = 4 * (lane >> 4) + 2 * ((lane >> 3) & 1) + ((lane >> 2) & 1);  // column of this lane's sums
    float* S = state + (size_t)h * SD * SD;
    float s[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 a = *(const float4*)(S + (size_t)(lane + 32 * r) * SD + j0);
        const float4 b = *(const float4*)(S + (size_t)(lane + 32 * r) * SD + j0 + 4);
        s[r][0] = a.x, s[r][1] = a.y, s[r][2] = a.z, s[r][3] = a.w;
        s[r][4] = b.x, s[r][5] = b.y, s[r][6] = b.z, s[r][7] = b.w;
    }
    const float scale = 1.0f / sqrtf((float)SD);
    for (int t = 0; t < T; ++t) {
        const float* kp = kn + ((size_t)t * nkh + kh) * SD;
        const float* qp = qn + ((size_t)t * nkh + kh) * SD;
        float k[4], q[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) k[r] = kp[lane + 32 * r], q[r] = qp[lane + 32 * r];
        const float vj = qkv[(size_t)t * C + 2 * nkh * SD + h * SD + j0 + mc];
        const float b = beta[t * nvh + h];
        const float eg = expf(g[t * nvh + h]);
        float p[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            float a = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s[r][c] *= eg;
                a = fmaf(s[r][c], k[r], a);
            }
            p[c] = a;
        }
        const float delta = (vj - gdn_red8(p, lane)) * b;  // for column mc
        float dl[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) dl[c] = __shfl_sync(0xffffffffu, delta, 4 * (c >> 2) * 4 + ((c >> 1) & 1) * 8 + (c & 1) * 4);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            float a = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s[r][c] = fmaf(k[r], dl[c], s[r][c]);
                a = fmaf(s[r][c], q[r], a);
            }
            p[c] = a;
        }
        const float o = gdn_red8(p, lane);
        if ((lane & 3) == 0) out[(size_t)t * nvh * SD + h * SD + j0 + mc] = o * scale;
    }
    if (commit) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            *(float4*)(S + (size_t)(lane + 32 * r) * SD + j0) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
            *(float4*)(S + (size_t)(lane + 32 * r) * SD + j0 + 4) = make_float4(s[r][4], s[r][5], s[r][6], s[r][7]);
        }
    }
}

// GDN core in one launch for small windows: one block of 128 threads per value head h (4 warps x 32 state columns).
// Per token: the block computes its beta and alpha rows of W_ba (BF16) against x (was a matvec), the gates
// (beta = sigmoid, g = softplus(alpha + dt) * a), the L2-normalized q/k of key head h % nkh, the delta-rule update, and
// the gated RMS norm of the head's 128 outputs (was gdn_out_norm). Same math as the separate kernels.
__global__ void __launch_bounds__(128) k_gdn_fused(const float* __restrict__ qkv, const float* __restrict__ x,
                                                   const uint16_t* __restrict__ wba, const float* __restrict__ dt,
                                                   const float* __restrict__ ssm_a, float* __restrict__ state,
                                                   const float* __restrict__ z, int ldz, const float* __restrict__ nw,
                                                   float* __restrict__ out, int T, int nkh, int nvh, int K, float eps,
                                                   int commit, float* __restrict__ beta_out,
                                                   float* __restrict__ g_out) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const int j = tid;  // state column
    const int kh = h % nkh;
    const int C = 2 * nkh * SD + nvh * SD;
    float* S = state + (size_t)h * SD * SD;
    float s[SD];
#pragma unroll
    for (int i = 0; i < SD; ++i) s[i] = S[i * SD + j];
    __shared__ float kq[2][SD];
    __shared__ float red[2][4];
    __shared__ float bg[2];
    const float scale = 1.0f / sqrtf((float)SD);
    for (int t = 0; t < T; ++t) {
        // beta / alpha rows h and nvh + h of W_ba against x_t
        const float* xt = x + (size_t)t * K;
        float pb = 0.f, pa = 0.f;
        for (int k = tid * 2; k < K; k += 256) {
            const uint32_t wb = *(const uint32_t*)(wba + (size_t)h * K + k);
            const uint32_t wa = *(const uint32_t*)(wba + (size_t)(nvh + h) * K + k);
            const float2 xv = *(const float2*)(xt + k);
            pb = fmaf(__uint_as_float(wb << 16), xv.x, pb);
            pb = fmaf(__uint_as_float(wb & 0xffff0000u), xv.y, pb);
            pa = fmaf(__uint_as_float(wa << 16), xv.x, pa);
            pa = fmaf(__uint_as_float(wa & 0xffff0000u), xv.y, pa);
        }
        pb = warp_sum(pb);
        pa = warp_sum(pa);
        // q and k of the key head: warp 0 takes k, warp 1 takes q (sum of squares over 128)
        const float* row = qkv + (size_t)t * C;
        if (lane == 0) {
            red[0][wi] = pb;
            red[1][wi] = pa;
        }
        if (wi < 2) {
            const float* src = row + (wi == 0 ? nkh * SD : 0) + kh * SD;
            float v[4], ss = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                v[r] = src[lane + 32 * r];
                ss += v[r] * v[r];
            }
            ss = warp_sum(ss);
            const float sc = rsqrtf(ss / SD + eps / SD);
#pragma unroll
            for (int r = 0; r < 4; ++r) kq[wi][lane + 32 * r] = (v[r] * sc) * (1.0f / sqrtf((float)SD));
        }
        __syncthreads();
        if (tid == 0) {
            const float b = red[0][0] + red[0][1] + red[0][2] + red[0][3];
            const float a = red[1][0] + red[1][1] + red[1][2] + red[1][3];
            bg[0] = sigm(b);
            bg[1] = softplus(a + dt[h]) * ssm_a[h];
            {
                beta_out[(size_t)t * nvh + h] = bg[0];
                g_out[(size_t)t * nvh + h] = bg[1];
            }
        }
        __syncthreads();
        const float vj = row[2 * nkh * SD + h * SD + j];
        const float beta = bg[0], eg = expf(bg[1]);
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < SD; ++i) {
            s[i] *= eg;
            sum += s[i] * kq[0][i];
        }
        const float delta = (vj - sum) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < SD; ++i) {
            s[i] += kq[0][i] * delta;
            o += s[i] * kq[1][i];
        }
        o *= scale;
        // gated RMS norm over the head's 128 outputs
        const float sq = warp_sum(o * o);
        __syncthreads();
        if (lane == 0) red[0][wi] = sq;
        __syncthreads();
        const float tot = red[0][0] + red[0][1] + red[0][2] + red[0][3];
        const float rs = rsqrtf(tot / SD + eps);
        const float zz = z[(size_t)t * ldz + h * SD + j];
        out[(size_t)t * nvh * SD + h * SD + j] = ((o * rs) * nw[j]) * sigm(zz);
        __syncthreads();
    }
    if (commit)
#pragma unroll
        for (int i = 0; i < SD; ++i) S[i * SD + j] = s[i];
}

// Round 6: k_gdn_fused with 4 threads per state column (512 threads per value head, 16 warps): part p = tid / 128
// holds rows [32 p, 32 p + 32) of column j = tid % 128 (32 registers of state instead of 128), the two sums over the
// 128 rows are 4 partial sums of 32 added in part order (an fp32 regrouping of k_gdn_fused's sums; SOLO_GDN4=0
// restores it). The old kernel ran 4 warps on 32 SMs and was latency-bound (~210 GB/s on the state).
// WB is the beta/alpha weight type: T_BF16 (the original path) or T_Q8_0 (the quantized model).
template <int WB>
__global__ void __launch_bounds__(512) k_gdn_fused4(const float* __restrict__ qkv, const float* __restrict__ x,
                                                    const uint16_t* __restrict__ wba, int wba_rb,
                                                    const float* __restrict__ dt,
                                                    const float* __restrict__ ssm_a, float* __restrict__ state,
                                                    const float* __restrict__ z, int ldz, const float* __restrict__ nw,
                                                    float* __restrict__ out, int T, int nkh, int nvh, int K, float eps,
                                                    int commit, float* __restrict__ beta_out,
                                                    float* __restrict__ g_out) {
    constexpr int NP = 4, RP = SD / NP;
    const int h = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const int j = tid % SD, pp = tid / SD;
    const int kh = h % nkh;
    const int C = 2 * nkh * SD + nvh * SD;
    float* S = state + (size_t)h * SD * SD + (size_t)pp * RP * SD;
    float s[RP];
#pragma unroll
    for (int i = 0; i < RP; ++i) s[i] = S[i * SD + j];
    __shared__ float kq[2][SD];
    __shared__ float red[2][16];
    __shared__ float part[2][NP][SD];
    __shared__ float bg[2];
    const float scale = 1.0f / sqrtf((float)SD);
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t)t * K;
        float pb = 0.f, pa = 0.f;
        if constexpr (WB == T_Q8_0) {
            const uint8_t* r0 = (const uint8_t*)wba + (size_t)h * wba_rb;
            const uint8_t* r1 = (const uint8_t*)wba + (size_t)(nvh + h) * wba_rb;
            for (int k = tid * 4; k < K; k += 2048) {
                const int blk = k / 32, off = k % 32;
                const block_q8_0* b0 = (const block_q8_0*)r0 + blk;
                const block_q8_0* b1 = (const block_q8_0*)r1 + blk;
                const float d0 = __half2float(b0->d), d1 = __half2float(b1->d);
                const float* xp = xt + k;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    pb = fmaf(d0 * (float)b0->qs[off + i], xp[i], pb);
                    pa = fmaf(d1 * (float)b1->qs[off + i], xp[i], pa);
                }
            }
        } else {
            for (int k = tid * 2; k < K; k += 1024) {
                const uint32_t wb = *(const uint32_t*)(wba + (size_t)h * K + k);
                const uint32_t wa = *(const uint32_t*)(wba + (size_t)(nvh + h) * K + k);
                const float2 xv = *(const float2*)(xt + k);
                pb = fmaf(__uint_as_float(wb << 16), xv.x, pb);
                pb = fmaf(__uint_as_float(wb & 0xffff0000u), xv.y, pb);
                pa = fmaf(__uint_as_float(wa << 16), xv.x, pa);
                pa = fmaf(__uint_as_float(wa & 0xffff0000u), xv.y, pa);
            }
        }
        pb = warp_sum(pb);
        pa = warp_sum(pa);
        const float* row = qkv + (size_t)t * C;
        if (lane == 0) {
            red[0][wi] = pb;
            red[1][wi] = pa;
        }
        if (wi < 2) {
            const float* src = row + (wi == 0 ? nkh * SD : 0) + kh * SD;
            float v[4], ss = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                v[r] = src[lane + 32 * r];
                ss += v[r] * v[r];
            }
            ss = warp_sum(ss);
            const float sc = rsqrtf(ss / SD + eps / SD);
#pragma unroll
            for (int r = 0; r < 4; ++r) kq[wi][lane + 32 * r] = (v[r] * sc) * (1.0f / sqrtf((float)SD));
        }
        __syncthreads();
        if (tid == 0) {
            float b = 0.f, a = 0.f;
            for (int w = 0; w < 16; ++w) b += red[0][w], a += red[1][w];
            bg[0] = sigm(b);
            bg[1] = softplus(a + dt[h]) * ssm_a[h];
            beta_out[(size_t)t * nvh + h] = bg[0];
            g_out[(size_t)t * nvh + h] = bg[1];
        }
        __syncthreads();
        const float vj = row[2 * nkh * SD + h * SD + j];
        const float beta = bg[0], eg = expf(bg[1]);
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < RP; ++i) {
            s[i] *= eg;
            sum += s[i] * kq[0][pp * RP + i];
        }
        part[0][pp][j] = sum;
        __syncthreads();
        sum = part[0][0][j] + part[0][1][j] + part[0][2][j] + part[0][3][j];
        const float delta = (vj - sum) * beta;
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < RP; ++i) {
            s[i] += kq[0][pp * RP + i] * delta;
            o += s[i] * kq[1][pp * RP + i];
        }
        part[1][pp][j] = o;
        __syncthreads();
        o = (part[1][0][j] + part[1][1][j] + part[1][2][j] + part[1][3][j]) * scale;
        // gated RMS norm over the head's 128 outputs (warps 0-3 = part 0 hold every column once)
        const float sq = warp_sum(o * o);
        if (lane == 0 && wi < 4) red[0][wi] = sq;
        __syncthreads();
        if (pp == 0) {
            const float tot = red[0][0] + red[0][1] + red[0][2] + red[0][3];
            const float rs = rsqrtf(tot / SD + eps);
            const float zz = z[(size_t)t * ldz + h * SD + j];
            out[(size_t)t * nvh * SD + h * SD + j] = ((o * rs) * nw[j]) * sigm(zz);
        }
        __syncthreads();
    }
    if (commit)
#pragma unroll
        for (int i = 0; i < RP; ++i) S[i * SD + j] = s[i];
}

// rmsnorm over each 128-value head, times the weight, times sigmoid(z) (build_norm_gated)
__global__ void k_gdn_out_norm(const float* __restrict__ o, const float* __restrict__ z, int ldz,
                               const float* __restrict__ w, float* __restrict__ out, int nvh, float eps) {
    const int th = blockIdx.x;  // t*nvh + h
    const int t = th / nvh, h = th % nvh;
    const int i = threadIdx.x;  // 128 threads
    const float x = o[(size_t)th * SD + i];
    const float ss = block_sum(x * x);
    const float scale = rsqrtf(ss / SD + eps);
    const float zz = z[(size_t)t * ldz + h * SD + i];
    out[(size_t)th * SD + i] = ((x * scale) * w[i]) * sigm(zz);
}

// ---------------------------------------------------------------- QSA attention

constexpr int HD = 256;

// in-place normalized Walsh-Hadamard transform of n values in shared memory (n threads)
__device__ void fwht_smem(float* v, int n, int tid) {
    for (int h = 1; h < n; h <<= 1) {
        __syncthreads();
        float a = 0.f, b = 0.f;
        int i = 0;
        const bool lead = (tid & h) == 0;
        if (lead) {
            i = tid;
            a = v[i];
            b = v[i + h];
        }
        __syncthreads();
        if (lead) {
            v[i] = a + b;
            v[i + h] = a - b;
        }
    }
    __syncthreads();
}

// blocks: (t, 0..n_head-1) q, (t, n_head..+n_kv-1) k, (t, n_head+n_kv..) v. 256 threads, one value each.
__global__ void k_qsa_prep(const float* __restrict__ qf, const float* __restrict__ kin, const float* __restrict__ vin,
                           const float* __restrict__ q_norm, const float* __restrict__ k_norm, float* __restrict__ q_out,
                           KVView kv, const int* __restrict__ dpos, int n_head, int n_kv, float eps, float rope_base, int n_rot) {
    const int t = blockIdx.x;
    const int hh = blockIdx.y;
    const int d = threadIdx.x;
    const int pos = *dpos + t;
    __shared__ float buf[HD];
    const bool is_q = hh < n_head;
    const bool is_k = !is_q && hh < n_head + n_kv;
    float x;
    if (is_q) x = qf[(size_t)t * n_head * 2 * HD + hh * 2 * HD + d];
    else if (is_k) x = kin[(size_t)t * n_kv * HD + (hh - n_head) * HD + d];
    else x = vin[(size_t)t * n_kv * HD + (hh - n_head - n_kv) * HD + d];
    if (is_q || is_k) {
        const float ss = block_sum(x * x);
        const float scale = rsqrtf(ss / HD + eps);
        x = (x * scale) * (is_q ? q_norm[d] : k_norm[d]);
        // neox rope on the first n_rot dims: pairs (i, i + n_rot/2)
        buf[d] = x;
        __syncthreads();
        const int half = n_rot / 2;
        if (d < n_rot) {
            const int i = d < half ? d : d - half;
            const float theta_scale = powf(rope_base, -2.0f / n_rot);
            const float theta = (float)pos * powf(theta_scale, (float)i);
            const float c = cosf(theta), s = sinf(theta);
            const float x0 = buf[i], x1 = buf[i + half];
            x = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
        }
        __syncthreads();
    }
    if (kv.int8) {
        // rotate: q and k by the 256 Hadamard, v by 64-blocks (llama.cpp's n_rot_k = 256, n_rot_v = 64)
        buf[d] = x;
        const int n = is_q || is_k ? HD : 64;
        const int base = is_q || is_k ? 0 : (d & ~63);
        __syncthreads();
        fwht_smem(buf + base, n, d - base);
        x = buf[d] * (is_q || is_k ? 0.0625f : 0.125f);
    }
    if (is_q) {
        q_out[((size_t)t * n_head + hh) * HD + d] = x;
        return;
    }
    const int h = is_k ? hh - n_head : hh - n_head - n_kv;
    void* cache = is_k ? kv.k : kv.v;
    if (kv.int8) {
        // q8_0 per 32 values; one warp is one block
        const float amax = warp_max(fabsf(x));
        const float dd = amax / 127.0f;
        const float id = dd ? 1.0f / dd : 0.0f;
        const int row = kv.ring > 0 ? pos % kv.ring : pos;
        block_q8_0* blk = (block_q8_0*)cache + ((size_t)row * n_kv + h) * (HD / 32) + d / 32;
        blk->qs[d % 32] = (int8_t)roundf(x * id);
        if ((d % 32) == 0) blk->d = __float2half(dd);
    } else {
        ((half*)cache)[((size_t)pos * n_kv + h) * HD + d] = __float2half(x);
    }
}

__device__ __forceinline__ void load_kv8(const KVView& kv, const void* cache, size_t row, int lane, float* v) {
    if (kv.int8) {
        const block_q8_0* b = (const block_q8_0*)cache + row * (HD / 32) + lane / 4;
        const float d = __half2float(b->d);
        const int8_t* q = b->qs + (lane % 4) * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = (float)q[i] * d;
    } else {
        const uint4 u = *((const uint4*)((const half*)cache + row * HD) + lane);
        const half2* h2 = (const half2*)&u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h2[i]);
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
        }
    }
}

// streaming (kvs.h): where the K/V rows of cell p are, as one int: bits 31-30 = 0 ring row, 1 cache row, 2 system memory, 3 staging row
__device__ __forceinline__ int kvs_code(const KVView& kv, int p) {
    if (p >= kv.lo) return p % kv.ring;
    const int s = kv.slot[p >> 2];
    if (s < 0) return (int)(0x80000000u | (unsigned)p);
    return (s & KVS_STAGE) ? (int)(0xC0000000u | (unsigned)((s & ~KVS_STAGE) * 4 + (p & 3))) : (0x40000000 | (s * 4 + (p & 3)));
}
// the 272-byte row of head h (n_kv = 2) of the K (val = 0) or V (val = 1) of a cell
__device__ __forceinline__ const block_q8_0* kvs_row(const KVView& kv, int code, int h, int val) {
    const unsigned w = (unsigned)code >> 30, r = (unsigned)code & 0x3FFFFFFFu;
    const uint8_t* b;
    if (w == 0) b = (const uint8_t*)(val ? kv.v : kv.k) + (size_t)(r >> 2) * KVS_HALF;
    else if (w == 1) b = (val ? kv.cv : kv.ck) + (long)(r >> 2) * kv.cstep;
    else if (w == 3) b = (val ? kv.sv : kv.sk) + (size_t)(r >> 2) * KVS_HALF;
    else b = kvs_host(kv, (int)(r >> 2)) + val * KVS_HALF;
    return (const block_q8_0*)(b + ((r & 3) * 2 + h) * 272);
}

// grid (n_kv, n_chunks, T), 256 threads = 8 warps, warp w is q head kvh*8 + w (GQA group of 8). The chunk's keys go
// through shared memory 16 at a time: K dequantized to fp32 once for all 8 heads, V kept as int8 + scales. Scores:
// lanes l and l+16 each take half the dims of key l. Online softmax per warp; lane owns output dims 8*lane..+7.
// part: per (t, head, chunk): m, l, acc[256] (merged by k_qsa_combine)
constexpr int AT = 16;  // keys per tile
template <bool S>
__global__ void __launch_bounds__(256) k_qsa_attend(const float* __restrict__ q, KVView kv, float* __restrict__ part,
                                                    const int* __restrict__ dpos, int n_head, int n_kv, float scale,
                                                    const int* __restrict__ cells, const int* __restrict__ ncell,
                                                    int lmax, int cell_chunk) {
    const int kvh = blockIdx.x, c = blockIdx.y, t = blockIdx.z;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = kvh * 8 + w;
    // dims 128..255 of a row sit one float later (index d + (d >= 128)), rows HD + 2 apart: the score loop's 32 lanes
    // (key kr = lane & 15, half = lane >> 4) then read 32 different banks (2 kr + half + d); was 4-way conflicted
    __shared__ float qs[8][HD + 2];
    __shared__ float Kf[AT][HD + 2];
    __shared__ __align__(8) int8_t Vi[AT][HD];
    __shared__ float Vd[AT][HD / 32];
    __shared__ int pos_s[AT];
    const int nl = cells ? ncell[t] : -1;
    const int* cl = nl >= 0 ? cells + (size_t)t * lmax : nullptr;
    const int pos0 = *dpos;
    const int limit = nl >= 0 ? nl : pos0 + t + 1;
    // chunk length from the position alone for windows of up to 16 tokens: every window size splits the keys
    // the same way, so a verified token gets the same sums as when decoded alone
    // cell_chunk > 0 (SOLO_ATTN_CELLS): a selected token's chunks have a fixed number of cells (about 2,050 whatever the position)
    const int chunk = nl >= 0 && cell_chunk > 0 ? cell_chunk
                                                : (pos0 + max((int)gridDim.z, 16) + (int)gridDim.y - 1) / (int)gridDim.y;
    const int p0 = c * chunk, p1 = min(limit, p0 + chunk);
    for (int i = threadIdx.x; i < 8 * HD; i += 256) qs[i / HD][i % HD + (i % HD >= 128)] = q[((size_t)t * n_head + kvh * 8) * HD + i];
    float m = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i0 = p0; i0 < p1; i0 += AT) {
        const int nk = min(AT, p1 - i0);
        __syncthreads();
        if (threadIdx.x < AT) {
            const int p = threadIdx.x < nk ? (cl ? cl[i0 + threadIdx.x] : i0 + threadIdx.x) : -1;
            pos_s[threadIdx.x] = S && p >= 0 ? kvs_code(kv, p) : p;
        }
        __syncthreads();
        {
            // thread: key r = tid/16, 16 values seg*16..+15
            const int r = threadIdx.x / 16, seg = threadIdx.x % 16;
            const int p = pos_s[r];
            if (S ? r < nk : p >= 0) {
                const size_t row = (size_t)p * n_kv + kvh;
                if (kv.int8) {
                    const block_q8_0* kb = (S ? kvs_row(kv, p, kvh, 0) : (const block_q8_0*)kv.k + row * (HD / 32)) + seg / 2;
                    const float d = __half2float(kb->d);
                    const int8_t* kq = kb->qs + (seg % 2) * 16;
#pragma unroll
                    for (int i = 0; i < 16; ++i) Kf[r][seg * 16 + (seg >= 8) + i] = (float)kq[i] * d;
                    const block_q8_0* vb = (S ? kvs_row(kv, p, kvh, 1) : (const block_q8_0*)kv.v + row * (HD / 32)) + seg / 2;
                    const int8_t* vq = vb->qs + (seg % 2) * 16;
#pragma unroll
                    for (int i = 0; i < 16; ++i) Vi[r][seg * 16 + i] = vq[i];
                    if ((seg % 2) == 0) Vd[r][seg / 2] = __half2float(vb->d);
                } else {
                    const half* kh = (const half*)kv.k + row * HD + seg * 16;
                    const half* vh = (const half*)kv.v + row * HD + seg * 16;
#pragma unroll
                    for (int i = 0; i < 16; ++i) Kf[r][seg * 16 + (seg >= 8) + i] = __half2float(kh[i]);
                    // f16 V: store as float through Kf-like path is not possible in int8 slots; use scale 1 and
                    // keep values in a second pass (below)
                    (void)vh;
                }
            }
        }
        __syncthreads();
        // scores
        const int kr = lane & 15, half_ = lane >> 4;
        float s = 0.f;
        {
            const float* kp = &Kf[kr][half_ * 129];
            const float* qp = &qs[w][half_ * 129];
#pragma unroll 8
            for (int d = 0; d < 128; ++d) s = fmaf(qp[d], kp[d], s);
        }
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        s = kr < nk ? s * scale : -INFINITY;
        float mx = s;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float mn = fmaxf(m, mx);
        const float pl = kr < nk ? expf(s - mn) : 0.f;
        float ps = pl;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
        const float corr = expf(m - mn);
        l = l * corr + ps;
        m = mn;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= corr;
        for (int j = 0; j < nk; ++j) {
            const float pj = __shfl_sync(0xffffffffu, pl, j);
            if (kv.int8) {
                const float vd = Vd[j][lane / 4] * pj;
                const int2 vw = *(const int2*)&Vi[j][lane * 8];  // one 8-byte load, not 8 byte loads
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int wv = i < 4 ? vw.x : vw.y;
                    acc[i] = fmaf((float)((wv << (24 - 8 * (i & 3))) >> 24), vd, acc[i]);
                }
            } else {
                const half* vh = (const half*)kv.v + ((size_t)pos_s[j] * n_kv + kvh) * HD + lane * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = fmaf(__half2float(vh[i]), pj, acc[i]);
            }
        }
    }
    const int nch = gridDim.y;
    float* o = part + (((size_t)t * n_head + h) * nch + c) * (HD + 2);
    if (lane == 0) {
        o[0] = m;
        o[1] = l;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) o[2 + lane * 8 + i] = acc[i];
}

// Prompt attention: grid (n_kv, n_chunks, ceil(T/TQ)); a block takes TQ consecutive tokens and the 8 q heads of one
// KV head, so each tile of AQ keys is dequantized into shared memory once for 8*TQ query rows. Warp w = head; lanes
// (l & 7) = key, (l >> 3) = quarter of the dims; each lane scores its key against the TQ tokens' queries. Causal
// limits per token; online softmax per (head, token); lane owns output dims 8*lane..+7.
constexpr int TQ = 4, AQ = 8;
__global__ void __launch_bounds__(256) k_qsa_attend_tq(const float* __restrict__ q, KVView kv, float* __restrict__ part,
                                                       const int* __restrict__ dpos, int T, int n_head, int n_kv,
                                                       float scale, const int* __restrict__ cells,
                                                       const int* __restrict__ ncell, int lmax) {
    const int kvh = blockIdx.x, c = blockIdx.y, t0 = blockIdx.z * TQ;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = kvh * 8 + w;
    __shared__ __align__(16) float qs[8][TQ][HD];
    __shared__ __align__(16) float Kf[AQ][HD + 4];
    __shared__ int8_t Vi[AQ][HD];
    __shared__ float Vd[AQ][HD / 32];
    __shared__ int pos_s[AQ];
    const int pos0 = *dpos;
    const int chunk = (pos0 + max(T, 16) + (int)gridDim.y - 1) / (int)gridDim.y;
    // per token: list (QSA selection) or dense causal range; the block's key range is the union
    int lim[TQ];
    const int* cl[TQ];
    int hi = 0;
#pragma unroll
    for (int j = 0; j < TQ; ++j) {
        const int t = min(t0 + j, T - 1);
        const int nl = cells ? ncell[t] : -1;
        cl[j] = nl >= 0 ? cells + (size_t)t * lmax : nullptr;
        lim[j] = t0 + j < T ? (nl >= 0 ? nl : pos0 + t + 1) : 0;
        hi = max(hi, lim[j]);
    }
    const bool sparse = cl[0] != nullptr;
    for (int i = threadIdx.x; i < 8 * TQ * HD; i += 256) {
        const int hh = i / (TQ * HD), j = (i / HD) % TQ, d = i % HD;
        const int t = min(t0 + j, T - 1);
        qs[hh][j][d] = q[((size_t)t * n_head + kvh * 8 + hh) * HD + d];
    }
    float m[TQ], l[TQ], acc[TQ][8];
#pragma unroll
    for (int j = 0; j < TQ; ++j) {
        m[j] = -INFINITY;
        l[j] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.f;
    }
    const int p0 = c * chunk, p1 = min(hi, p0 + chunk);
    const int kr = lane & 7, qd = lane >> 3;
    for (int i0 = p0; i0 < p1; i0 += AQ) {
        const int nk = min(AQ, p1 - i0);
        __syncthreads();
        // sparse mode: the tokens of a group have their own lists; this kernel is only used dense or with one token
        if (threadIdx.x < AQ) pos_s[threadIdx.x] = threadIdx.x < nk ? (sparse ? cl[0][i0 + threadIdx.x] : i0 + threadIdx.x) : -1;
        __syncthreads();
        {
            const int r = threadIdx.x / 32, seg = threadIdx.x % 32;  // key r, 8 values seg*8..+7
            const int p = pos_s[r];
            if (p >= 0) {
                const size_t row = (size_t)p * n_kv + kvh;
                if (kv.int8) {
                    const block_q8_0* kb = (const block_q8_0*)kv.k + row * (HD / 32) + seg / 4;
                    const float d = __half2float(kb->d);
                    const int8_t* kq = kb->qs + (seg % 4) * 8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) Kf[r][seg * 8 + i] = (float)kq[i] * d;
                    const block_q8_0* vb = (const block_q8_0*)kv.v + row * (HD / 32) + seg / 4;
                    const int8_t* vq = vb->qs + (seg % 4) * 8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) Vi[r][seg * 8 + i] = vq[i];
                    if ((seg % 4) == 0) Vd[r][seg / 4] = __half2float(vb->d);
                } else {
                    const half* kh = (const half*)kv.k + row * HD + seg * 8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) Kf[r][seg * 8 + i] = __half2float(kh[i]);
                }
            }
        }
        __syncthreads();
        float s[TQ];
        {
            const float* kp = &Kf[kr][qd * 64];
#pragma unroll
            for (int j = 0; j < TQ; ++j) {
                const float* qp = &qs[w][j][qd * 64];
                float a = 0.f;
#pragma unroll 8
                for (int d = 0; d < 64; ++d) a = fmaf(qp[d], kp[d], a);
                a += __shfl_xor_sync(0xffffffffu, a, 8);
                a += __shfl_xor_sync(0xffffffffu, a, 16);
                const int p = pos_s[kr];
                s[j] = (kr < nk && i0 + kr < lim[j]) ? a * scale : -INFINITY;
                (void)p;
            }
        }
#pragma unroll
        for (int j = 0; j < TQ; ++j) {
            float mx = s[j];
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float mn = fmaxf(m[j], mx);
            const float pl = s[j] == -INFINITY ? 0.f : expf(s[j] - mn);
            float ps = pl;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
            const float corr = mn == -INFINITY ? 1.f : expf(m[j] - mn);
            l[j] = l[j] * corr + ps;
            m[j] = mn;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[j][i] *= corr;
            for (int k = 0; k < nk; ++k) {
                const float pk = __shfl_sync(0xffffffffu, pl, k);
                if (kv.int8) {
                    const float vd = Vd[k][lane / 4] * pk;
                    const int8_t* vr = &Vi[k][lane * 8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[j][i] = fmaf((float)vr[i], vd, acc[j][i]);
                } else {
                    const half* vh = (const half*)kv.v + ((size_t)pos_s[k] * n_kv + kvh) * HD + lane * 8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(__half2float(vh[i]), pk, acc[j][i]);
                }
            }
        }
    }
    const int nch = gridDim.y;
#pragma unroll
    for (int j = 0; j < TQ; ++j) {
        const int t = t0 + j;
        if (t >= T) break;
        float* o = part + (((size_t)t * n_head + h) * nch + c) * (HD + 2);
        if (lane == 0) {
            o[0] = m[j];
            o[1] = l[j];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) o[2 + lane * 8 + i] = acc[j][i];
    }
}

// merge the chunks of (t, head); undo the V rotation for int8
// q8_0 byte b of a 16-bit word w (bytes already XORed with 0x80) as an exact float: 2^23 + 128 + q - (2^23 + 128)
__device__ __forceinline__ float gn_q8f(uint32_t w, int i) {
    return __int_as_float((int)__byte_perm(w, 0x4B000000u, 0x7540 | i)) - 8388736.f;
}
// 16 values [16 seg, +16) of a q8_0 cache row (8 blocks of 32) as floats q * d, in two-byte loads (34-byte blocks)
__device__ __forceinline__ void gn_kv16(const block_q8_0* row, int seg, float* v) {
    const block_q8_0* b = row + seg / 2;
    const float d = __half2float(b->d);
    const uint16_t* w = (const uint16_t*)(b->qs + (seg % 2) * 16);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint32_t x = (uint32_t)w[e] ^ 0x8080u;
        v[2 * e] = gn_q8f(x, 0) * d;
        v[2 * e + 1] = gn_q8f(x, 1) * d;
    }
}

// Sparse prompt attention (QSA cell lists, windows of 17+ tokens, int8 cache; SOLO_ATTN_S, default on): grid
// (n_kv, n_chunks, T), one token and the 8 q heads of one KV head per block. Keys go in sub-chunks of up to SC:
// pass 1 scores every key of the sub-chunk against the 8 heads (each K tile dequantized to fp32 in shared memory once
// for all heads; thread = 2 heads x 2 keys x one 32-dim q8_0 block, the partial dots summed over the 8 blocks by
// shuffles), then one softmax update per head (running max, the output rescaled once per sub-chunk), then pass 2
// adds p v (each V tile dequantized once; thread = 4 heads x 2 dims). fp32 throughout, the same products as
// k_qsa_attend regrouped (and v = q d formed before the multiply by p). Output as k_qsa_attend (k_qsa_combine).
constexpr int SC = 256, ST = 16;
template <bool S_>
__global__ void __launch_bounds__(256) k_qsa_attend_s(const float* __restrict__ q, KVView kv, float* __restrict__ part,
                                                      const int* __restrict__ dpos, int T, int n_head, int n_kv,
                                                      float scale, const int* __restrict__ cells,
                                                      const int* __restrict__ ncell, int lmax, int t1) {
    const int kvh = blockIdx.x, c = blockIdx.y, t = t1 + blockIdx.z, tid = threadIdx.x;
    __shared__ __align__(16) float buf[ST][HD];  // K tile (32-dim block b rotated by 4 b floats) or V tile
    __shared__ __align__(16) float S[SC][8];     // scores, then probabilities, [key][head]
    __shared__ float Mh[8], Lh[8], Ch[8];
    __shared__ int pos_s[SC];
    const int nl = cells ? ncell[t] : -1;
    const int* cl = nl >= 0 ? cells + (size_t)t * lmax : nullptr;
    const int pos0 = *dpos;
    const int limit = nl >= 0 ? nl : pos0 + t + 1;
    const int chunk = (pos0 + max(T, 16) + (int)gridDim.y - 1) / (int)gridDim.y;
    const int p0 = c * chunk, p1 = min(limit, p0 + chunk);
    const int ds = tid & 7, kp = (tid >> 3) & 7, hp = tid >> 6;  // scores: block ds, keys 2kp+{0,1}, heads 2hp+{0,1}
    const int hq = tid >> 7, dv = (tid & 127) * 2;                // values: heads 4hq..+3, dims dv, dv+1
    float qr[2][32];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 32; i += 4) {
            const float4 x = *(const float4*)(q + ((size_t)t * n_head + kvh * 8 + 2 * hp + h) * HD + ds * 32 + i);
            qr[h][i] = x.x, qr[h][i + 1] = x.y, qr[h][i + 2] = x.z, qr[h][i + 3] = x.w;
        }
    float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
    if (tid < 8) Mh[tid] = -INFINITY, Lh[tid] = 0.f;
    for (int s0 = p0; s0 < p1; s0 += SC) {
        const int ns = min(SC, p1 - s0);
        __syncthreads();
        for (int i = tid; i < ns; i += 256) {
            const int p = cl ? cl[s0 + i] : s0 + i;
            pos_s[i] = S_ ? kvs_code(kv, p) : p;
        }
        __syncthreads();
        for (int k0 = 0; k0 < ns; k0 += ST) {  // pass 1: scores
            const int nk = min(ST, ns - k0);
            {
                const int r = tid >> 4, seg = tid & 15;
                if (r < nk) {
                    float v[16];
                    gn_kv16(S_ ? kvs_row(kv, pos_s[k0 + r], kvh, 0)
                               : (const block_q8_0*)kv.k + ((size_t)pos_s[k0 + r] * n_kv + kvh) * (HD / 32), seg, v);
                    const int bb = seg / 2, i0 = (seg % 2) * 16;
#pragma unroll
                    for (int e = 0; e < 16; e += 4)
                        *(float4*)&buf[r][bb * 32 + ((i0 + e + 4 * bb) & 31)] = make_float4(v[e], v[e + 1], v[e + 2], v[e + 3]);
                }
            }
            __syncthreads();
            float sc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll
            for (int i = 0; i < 32; i += 4) {
                const int o = ds * 32 + ((i + 4 * ds) & 31);
                const float4 a = *(const float4*)&buf[2 * kp][o], b = *(const float4*)&buf[2 * kp + 1][o];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    sc[h][0] = fmaf(qr[h][i], a.x, sc[h][0]);
                    sc[h][0] = fmaf(qr[h][i + 1], a.y, sc[h][0]);
                    sc[h][0] = fmaf(qr[h][i + 2], a.z, sc[h][0]);
                    sc[h][0] = fmaf(qr[h][i + 3], a.w, sc[h][0]);
                    sc[h][1] = fmaf(qr[h][i], b.x, sc[h][1]);
                    sc[h][1] = fmaf(qr[h][i + 1], b.y, sc[h][1]);
                    sc[h][1] = fmaf(qr[h][i + 2], b.z, sc[h][1]);
                    sc[h][1] = fmaf(qr[h][i + 3], b.w, sc[h][1]);
                }
            }
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    float s = sc[h][kk];
                    s += __shfl_xor_sync(0xffffffffu, s, 1);
                    s += __shfl_xor_sync(0xffffffffu, s, 2);
                    s += __shfl_xor_sync(0xffffffffu, s, 4);
                    if (ds == 0 && 2 * kp + kk < nk) S[k0 + 2 * kp + kk][2 * hp + h] = s * scale;
                }
            __syncthreads();
        }
        {  // softmax update: warp w = head w
            const int w = tid >> 5, lane = tid & 31;
            float mx = -INFINITY;
            for (int k = lane; k < ns; k += 32) mx = fmaxf(mx, S[k][w]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float mo = Mh[w], mn = fmaxf(mo, mx);
            float ps = 0.f;
            for (int k = lane; k < ns; k += 32) {
                const float p = expf(S[k][w] - mn);
                S[k][w] = p;
                ps += p;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
            __syncwarp();
            if (lane == 0) {
                const float corr = expf(mo - mn);
                Ch[w] = corr;
                Lh[w] = Lh[w] * corr + ps;
                Mh[w] = mn;
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float cr = Ch[4 * hq + h];
            acc[h][0] *= cr;
            acc[h][1] *= cr;
        }
        for (int k0 = 0; k0 < ns; k0 += ST) {  // pass 2: values
            const int nk = min(ST, ns - k0);
            {
                const int r = tid >> 4, seg = tid & 15;
                if (r < nk) {
                    float v[16];
                    gn_kv16(S_ ? kvs_row(kv, pos_s[k0 + r], kvh, 1)
                               : (const block_q8_0*)kv.v + ((size_t)pos_s[k0 + r] * n_kv + kvh) * (HD / 32), seg, v);
#pragma unroll
                    for (int e = 0; e < 16; e += 4)
                        *(float4*)&buf[r][seg * 16 + e] = make_float4(v[e], v[e + 1], v[e + 2], v[e + 3]);
                }
            }
            __syncthreads();
            for (int j = 0; j < nk; ++j) {
                const float2 v = *(const float2*)&buf[j][dv];
                const float4 p = *(const float4*)&S[k0 + j][4 * hq];
                acc[0][0] = fmaf(p.x, v.x, acc[0][0]);
                acc[0][1] = fmaf(p.x, v.y, acc[0][1]);
                acc[1][0] = fmaf(p.y, v.x, acc[1][0]);
                acc[1][1] = fmaf(p.y, v.y, acc[1][1]);
                acc[2][0] = fmaf(p.z, v.x, acc[2][0]);
                acc[2][1] = fmaf(p.z, v.y, acc[2][1]);
                acc[3][0] = fmaf(p.w, v.x, acc[3][0]);
                acc[3][1] = fmaf(p.w, v.y, acc[3][1]);
            }
            __syncthreads();
        }
    }
    __syncthreads();
    const int nch = gridDim.y;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float* o = part + (((size_t)t * n_head + kvh * 8 + 4 * hq + h) * nch + c) * (HD + 2);
        if ((tid & 127) == 0) {
            o[0] = Mh[4 * hq + h];
            o[1] = Lh[4 * hq + h];
        }
        o[2 + dv] = acc[h][0];
        o[2 + dv + 1] = acc[h][1];
    }
}

__global__ void k_qsa_combine(const float* __restrict__ part, float* __restrict__ out, int n_head, int nch,
                              int int8) {
    const int t = blockIdx.x, h = blockIdx.y;
    const int d = threadIdx.x;  // 256 threads
    const float* p = part + ((size_t)t * n_head + h) * nch * (HD + 2);
    float M = -INFINITY;
    for (int c = 0; c < nch; ++c) M = fmaxf(M, p[c * (HD + 2)]);
    float L = 0.f, acc = 0.f;
    for (int c = 0; c < nch; ++c) {
        const float mc = p[c * (HD + 2)];
        if (mc == -INFINITY) continue;
        const float f = expf(mc - M);
        L += p[c * (HD + 2) + 1] * f;
        acc += p[c * (HD + 2) + 2 + d] * f;
    }
    float x = acc / L;
    if (int8) {
        __shared__ float buf[HD];
        buf[d] = x;
        __syncthreads();
        fwht_smem(buf + (d & ~63), 64, d & 63);
        x = buf[d] * 0.125f;
    }
    out[((size_t)t * n_head + h) * HD + d] = x;
}

__global__ void k_qsa_combine_gate(const float* __restrict__ part, float* __restrict__ out, int n_head, int nch,
                                    int int8, const float* __restrict__ qf) {
    const int t = blockIdx.x, h = blockIdx.y;
    const int d = threadIdx.x;
    const float* p = part + ((size_t)t * n_head + h) * nch * (HD + 2);
    float M = -INFINITY;
    for (int c = 0; c < nch; ++c) M = fmaxf(M, p[c * (HD + 2)]);
    float L = 0.f, acc = 0.f;
    for (int c = 0; c < nch; ++c) {
        const float mc = p[c * (HD + 2)];
        if (mc == -INFINITY) continue;
        const float f = expf(mc - M);
        L += p[c * (HD + 2) + 1] * f;
        acc += p[c * (HD + 2) + 2 + d] * f;
    }
    float x = acc / L;
    if (int8) {
        __shared__ float buf[HD];
        buf[d] = x;
        __syncthreads();
        fwht_smem(buf + (d & ~63), 64, d & 63);
        x = buf[d] * 0.125f;
    }
    x *= sigm(qf[(size_t)t * n_head * 2 * HD + h * 2 * HD + HD + d]);
    out[((size_t)t * n_head + h) * HD + d] = x;
}

__global__ void k_gate_sigmoid_mul(float* __restrict__ o, const float* __restrict__ qf, int n_head) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // < n_head*256
    const int h = i / HD, d = i % HD;
    o[(size_t)t * n_head * HD + i] *= sigm(qf[(size_t)t * n_head * 2 * HD + h * 2 * HD + HD + d]);
}

// ---------------------------------------------------------------- MoE

// softmax over the experts, top n_used (descending), weights renormalized (build_moe_ffn, SOFTMAX, norm_w).
// One block of n_expert (256) threads per token: each expert finds its rank (experts with a higher probability, or an
// equal one and a lower index) by comparing against all others in shared memory; the top n_used place themselves.
// Same softmax arithmetic; selection in two steps. Each warp ranks its 32 values among themselves (shuffles) and keeps
// its top 8 as candidates; the 64 candidates are ranked among each other. Order: pe descending, then index ascending
// (a strict total order). A value outside its warp's top 8 has 8 better values, so it is not in the top 8, and every
// value better than a top-8 value is a candidate: ranks among the candidates equal the full ranks for the top 8.
__global__ void __launch_bounds__(256) k_router_topk(const float* __restrict__ logits, int* __restrict__ ids,
                                             float* __restrict__ w, int n_expert, int n_used) {
    const int t = blockIdx.x, e = threadIdx.x, lane = e & 31, wp = e >> 5;
    __shared__ float red[8];
    __shared__ float cp[64];
    __shared__ int ce[64];
    __shared__ float selw[8];
    const float x = logits[(size_t)t * n_expert + e];
    float mx = warp_max(x);
    if (lane == 0) red[wp] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    const float ex = expf(x - mx);
    float s = warp_sum(ex);
    if (lane == 0) red[wp] = s;
    __syncthreads();
    s = red[0];
    for (int i = 1; i < 8; ++i) s += red[i];
    const float pe = ex * (1.0f / s);
    int lr = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float q = __shfl_sync(0xffffffffu, pe, j);
        lr += (q > pe) || (q == pe && j < lane);
    }
    if (lr < 8) {
        cp[wp * 8 + lr] = pe;
        ce[wp * 8 + lr] = e;
    }
    __syncthreads();
    if (e < 64) {
        const float v = cp[e];
        const int ie = ce[e];
        int rank = 0;
#pragma unroll 16
        for (int j = 0; j < 64; ++j) {
            const float q = cp[j];
            const int iq = ce[j];
            rank += (q > v) || (q == v && iq < ie);
        }
        if (rank < n_used) {
            selw[rank] = v;
            ids[t * n_used + rank] = ie;
        }
    }
    __syncthreads();
    if (e < n_used) {
        float sum = 0.f;
        for (int k = 0; k < n_used; ++k) sum += selw[k];
        sum = fmaxf(sum, 6.103515625e-5f);
        w[t * n_used + e] = selw[e] / sum;
    }
}

__global__ void k_empty(const float* l, int* i, float* w, int, int) { if (threadIdx.x == 999) w[0] = l[0]; }

constexpr int MWPB = 4;

// Expert kernels for decode and draft verification (T <= 16 tokens, 8 experts each). Persistent blocks: each warp
// takes work units in turn. Software pipeline: while a warp decodes unit u from shared memory, the raw rows of its
// next unit are already loading into registers (coalesced 4-byte loads; expert rows are 4-byte aligned). The IQ
// lookup tables sit in shared memory for the whole block.
constexpr int SGW = 8;            // warps per block
constexpr int MOE_BLOCKS = 56 * 3;
template <int T> constexpr int rw_gu() { return (sb_bytes<T>() * 8 / 4 + 31) / 32; }  // words/lane, K = 2048 row
template <int T> constexpr int rw_dn() { return (sb_bytes<T>() * 2 / 4 + 31) / 32; }  // words/lane, K = 512 row

// unit = (token-slot ts, row r): h[ts][r] = silu(Wg_e[r].x_t) * (Wu_e[r].x_t); K = 2048
template <int TG>
__global__ void __launch_bounds__(SGW * 32) k_moe_gate_up(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                        size_t rbg, size_t rbu, int M, const float* __restrict__ x,
                                                        const int* __restrict__ ids, float* __restrict__ h,
                                                        int n_used, int nunits) {
    constexpr int RW = rw_gu<TG>();
    __shared__ __align__(16) uint32_t sm[SGW][2][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TG>() > 0 ? qtab_words<TG>() : 1];
    const QTab tb = qtab_load<TG>(tabs);
    __syncthreads();
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const int words = (int)(rbg / 4);
    uint32_t rg[RW], ru[RW];
    auto fetch = [&](int u) {
        const int ts = u / M, r = u % M;
        const int e = ids[ts];
        const uint32_t* sg = (const uint32_t*)(Wg + ((size_t)e * M + r) * rbg);
        const uint32_t* su = (const uint32_t*)(Wu + ((size_t)e * M + r) * rbu);
#pragma unroll
        for (int k = 0; k < RW; ++k) {
            const int w = lane + 32 * k;
            if (w < words) {
                rg[k] = __ldg(sg + w);
                ru[k] = __ldg(su + w);
            }
        }
    };
    int u = blockIdx.x * SGW + wi;
    const int stride = gridDim.x * SGW;
    if (u >= nunits) return;
    fetch(u);
    while (true) {
        __syncwarp();
#pragma unroll
        for (int k = 0; k < RW; ++k) {
            sm[wi][0][lane + 32 * k] = rg[k];
            sm[wi][1][lane + 32 * k] = ru[k];
        }
        __syncwarp();
        const int cur = u;
        u += stride;
        if (u < nunits) fetch(u);
        const int ts = cur / M, r = cur % M, t = ts / n_used;
        const float* xt = x + (size_t)t * 2048;
        float ag[1] = {0.f}, au[1] = {0.f};
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            float xv[1][8];
            const float4* xp = (const float4*)(xt + sb * 256 + lane * 8);
            const float4 a = __ldg(xp), b = __ldg(xp + 1);
            xv[0][0] = a.x; xv[0][1] = a.y; xv[0][2] = a.z; xv[0][3] = a.w;
            xv[0][4] = b.x; xv[0][5] = b.y; xv[0][6] = b.z; xv[0][7] = b.w;
            dotq<TG, 1>((const uint8_t*)sm[wi][0], sb, lane, xv, ag, tb);
            dotq<TG, 1>((const uint8_t*)sm[wi][1], sb, lane, xv, au, tb);
        }
        const float g = warp_sum(ag[0]);
        const float uu = warp_sum(au[0]);
        if (lane == 0) h[(size_t)ts * M + r] = silu(g) * uu;
        if (u >= nunits) break;
    }
}

// unit = (token t, row r): y[t][r] = sum_slot w[t][slot] * (Wd_e[r] . h[t][slot]), slots in order; K = 512
template <int TD>
__global__ void __launch_bounds__(SGW * 32) k_moe_down(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                     const float* __restrict__ h, const int* __restrict__ ids,
                                                     const float* __restrict__ w, float* __restrict__ y, int nunits) {
    constexpr int RW = rw_dn<TD>();
    __shared__ __align__(16) uint32_t sm[SGW][8][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TD>() > 0 ? qtab_words<TD>() : 1];
    const QTab tb = qtab_load<TD>(tabs);
    __syncthreads();
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const int words = (int)(rb / 4);
    uint32_t rr[8][RW];
    auto fetch = [&](int u) {
        const int t = u / M, r = u % M;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint32_t* src = (const uint32_t*)(Wd + ((size_t)ids[t * 8 + s] * M + r) * rb);
#pragma unroll
            for (int k = 0; k < RW; ++k) {
                const int wd = lane + 32 * k;
                if (wd < words) rr[s][k] = __ldg(src + wd);
            }
        }
    };
    int u = blockIdx.x * SGW + wi;
    const int stride = gridDim.x * SGW;
    if (u >= nunits) return;
    fetch(u);
    while (true) {
        __syncwarp();
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int k = 0; k < RW; ++k) sm[wi][s][lane + 32 * k] = rr[s][k];
        __syncwarp();
        const int cur = u;
        u += stride;
        if (u < nunits) fetch(u);
        const int t = cur / M, r = cur % M;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float* ht = h + ((size_t)t * 8 + s) * 512;
            float a1[1] = {0.f};
#pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                float xv[1][8];
                const float4* xp = (const float4*)(ht + sb * 256 + lane * 8);
                const float4 p = xp[0], q = xp[1];
                xv[0][0] = p.x; xv[0][1] = p.y; xv[0][2] = p.z; xv[0][3] = p.w;
                xv[0][4] = q.x; xv[0][5] = q.y; xv[0][6] = q.z; xv[0][7] = q.w;
                dotq<TD, 1>((const uint8_t*)sm[wi][s], sb, lane, xv, a1, tb);
            }
            acc += warp_sum(a1[0]) * w[t * 8 + s];
        }
        if (lane == 0) y[(size_t)t * M + r] = acc;
        if (u >= nunits) break;
    }
}


// Vectorized fetch variants for the production expert types: 16-byte coalesced row loads into registers,
// staged to the same shared row layout; the dotq decode and per-row accumulation order are unchanged.
template <int TG>
__global__ void __launch_bounds__(SGW * 32) k_moe_gate_up_v(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                          size_t rbg, size_t rbu, int M, const float* __restrict__ x,
                                                          const int* __restrict__ ids, float* __restrict__ h,
                                                          int n_used, int nunits) {
    constexpr int RB = 8 * sb_bytes<TG>();
    constexpr int VEC = RB / 16;
    constexpr int NV = (VEC + 31) / 32;
    constexpr int RW = rw_gu<TG>();
    static_assert(RB % 16 == 0, "moe gate/up row must be 16-byte aligned");
    __shared__ __align__(16) uint32_t sm[SGW][2][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TG>() > 0 ? qtab_words<TG>() : 1];
    const QTab tb = qtab_load<TG>(tabs);
    __syncthreads();
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    uint4 rg[NV], ru[NV];
    auto fetch = [&](int u) {
        const int ts = u / M, r = u % M;
        const int e = ids[ts];
        const uint4* vg = (const uint4*)(Wg + ((size_t)e * M + r) * rbg);
        const uint4* vu = (const uint4*)(Wu + ((size_t)e * M + r) * rbu);
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            const int v = lane + 32 * k;
            if (v < VEC) {
                rg[k] = ldw128(vg + v);
                ru[k] = ldw128(vu + v);
            }
        }
    };
    int u = blockIdx.x * SGW + wi;
    const int stride = gridDim.x * SGW;
    if (u >= nunits) return;
    fetch(u);
    while (true) {
        __syncwarp();
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            const int v = lane + 32 * k;
            if (v < VEC) {
                *(uint4*)&sm[wi][0][4 * v] = rg[k];
                *(uint4*)&sm[wi][1][4 * v] = ru[k];
            }
        }
        __syncwarp();
        const int cur = u;
        u += stride;
        if (u < nunits) fetch(u);
        const int ts = cur / M, r = cur % M, t = ts / n_used;
        const float* xt = x + (size_t)t * 2048;
        float ag[1] = {0.f}, au[1] = {0.f};
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            float xv[1][8];
            const float4* xp = (const float4*)(xt + sb * 256 + lane * 8);
            const float4 a = __ldg(xp), b = __ldg(xp + 1);
            xv[0][0] = a.x; xv[0][1] = a.y; xv[0][2] = a.z; xv[0][3] = a.w;
            xv[0][4] = b.x; xv[0][5] = b.y; xv[0][6] = b.z; xv[0][7] = b.w;
            dotq<TG, 1>((const uint8_t*)sm[wi][0], sb, lane, xv, ag, tb);
            dotq<TG, 1>((const uint8_t*)sm[wi][1], sb, lane, xv, au, tb);
        }
        const float g = warp_sum(ag[0]);
        const float uu = warp_sum(au[0]);
        if (lane == 0) h[(size_t)ts * M + r] = silu(g) * uu;
        if (u >= nunits) break;
    }
}

template <int TD>
__global__ void __launch_bounds__(SGW * 32) k_moe_down_v(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                       const float* __restrict__ h, const int* __restrict__ ids,
                                                       const float* __restrict__ w, float* __restrict__ y, int nunits) {
    constexpr int RB = 2 * sb_bytes<TD>();
    constexpr int VEC = RB / 16;
    constexpr int NV = (VEC + 31) / 32;
    constexpr int RW = rw_dn<TD>();
    static_assert(RB % 16 == 0, "moe down row must be 16-byte aligned");
    __shared__ __align__(16) uint32_t sm[SGW][8][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TD>() > 0 ? qtab_words<TD>() : 1];
    const QTab tb = qtab_load<TD>(tabs);
    __syncthreads();
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    uint4 rr[8][NV];
    auto fetch = [&](int u) {
        const int t = u / M, r = u % M;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint4* vsrc = (const uint4*)(Wd + ((size_t)ids[t * 8 + s] * M + r) * rb);
#pragma unroll
            for (int k = 0; k < NV; ++k) {
                const int v = lane + 32 * k;
                if (v < VEC) rr[s][k] = ldw128(vsrc + v);
            }
        }
    };
    int u = blockIdx.x * SGW + wi;
    const int stride = gridDim.x * SGW;
    if (u >= nunits) return;
    fetch(u);
    while (true) {
        __syncwarp();
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int k = 0; k < NV; ++k) {
                const int v = lane + 32 * k;
                if (v < VEC) *(uint4*)&sm[wi][s][4 * v] = rr[s][k];
            }
        __syncwarp();
        const int cur = u;
        u += stride;
        if (u < nunits) fetch(u);
        const int t = cur / M, r = cur % M;
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float* ht = h + ((size_t)t * 8 + s) * 512;
            float a1[1] = {0.f};
#pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                float xv[1][8];
                const float4* xp = (const float4*)(ht + sb * 256 + lane * 8);
                const float4 p = xp[0], q = xp[1];
                xv[0][0] = p.x; xv[0][1] = p.y; xv[0][2] = p.z; xv[0][3] = p.w;
                xv[0][4] = q.x; xv[0][5] = q.y; xv[0][6] = q.z; xv[0][7] = q.w;
                dotq<TD, 1>((const uint8_t*)sm[wi][s], sb, lane, xv, a1, tb);
            }
            acc += warp_sum(a1[0]) * w[t * 8 + s];
        }
        if (lane == 0) y[(size_t)t * M + r] = acc;
        if (u >= nunits) break;
    }
}

// Slot-streamed down kernel for Q4_K/IQ4_XS: one R-row tile per unit, one expert slot staged at a time.
// The next slot's rows are loaded while the current slot's rows are dotted, so registers/shared stay small;
// the per-row reduction order is the old kernel's (slot order, dot over both super-blocks, then warp_sum).
template <int TD, int R>
__global__ void __launch_bounds__(SGW * 32) k_moe_down_s(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                       const float* __restrict__ h, const int* __restrict__ ids,
                                                       const float* __restrict__ w, float* __restrict__ y, int nunits,
                                                       int ntiles, int accum) {
    constexpr int RB = 2 * sb_bytes<TD>();
    constexpr int VEC = RB / 16;
    constexpr int VN = R * VEC;
    constexpr int NV = (VN + 31) / 32;
    constexpr int RW = rw_dn<TD>();
    static_assert(RB % 16 == 0, "moe down row must be 16-byte aligned");
    __shared__ __align__(16) uint32_t sm[SGW][R][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TD>() > 0 ? qtab_words<TD>() : 1];
    const QTab tb = qtab_load<TD>(tabs);
    __syncthreads();
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    uint4 rr[NV];
    auto fetch_slot = [&](int unit, int s) {
        const int t = unit / ntiles, r0 = (unit % ntiles) * R;
        const int e = ids[t * 8 + s];
        const uint4* vsrc = (const uint4*)(Wd + ((size_t)e * M + r0) * rb);
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            const int v = lane + 32 * k;
            if (v < VN) rr[k] = ldw128(vsrc + v);
        }
    };
    int unit = blockIdx.x * SGW + wi;
    const int stride = gridDim.x * SGW;
    if (unit >= nunits) return;
    fetch_slot(unit, 0);
    while (true) {
        const int t = unit / ntiles, tile = unit % ntiles, r0 = tile * R;
        float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            __syncwarp();
#pragma unroll
            for (int k = 0; k < NV; ++k) {
                const int v = lane + 32 * k;
                if (v < VN) {
                    const int r = v / VEC, vw = v % VEC;
                    *(uint4*)&sm[wi][r][4 * vw] = rr[k];
                }
            }
            __syncwarp();
            const int ns = (s == 7) ? 0 : s + 1;
            const int nu = (s == 7) ? unit + stride : unit;
            if (nu < nunits) fetch_slot(nu, ns);
            const float* ht = h + ((size_t)t * 8 + s) * 512;
            float a[R][1];
#pragma unroll
            for (int r = 0; r < R; ++r) a[r][0] = 0.f;
#pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                float xv[1][8];
                const float4* xp = (const float4*)(ht + sb * 256 + lane * 8);
                const float4 p = __ldg(xp), q = __ldg(xp + 1);
                xv[0][0] = p.x; xv[0][1] = p.y; xv[0][2] = p.z; xv[0][3] = p.w;
                xv[0][4] = q.x; xv[0][5] = q.y; xv[0][6] = q.z; xv[0][7] = q.w;
#pragma unroll
                for (int r = 0; r < R; ++r)
                    dotq<TD, 1>((const uint8_t*)sm[wi][r], sb, lane, xv, a[r], tb);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] += warp_sum(a[r][0]) * w[t * 8 + s];
            __syncwarp();
        }
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const size_t off = (size_t)t * M + r0 + r;
                if (accum) y[off] += acc[r]; else y[off] = acc[r];
            }
        }
        if (unit + stride >= nunits) break;
        unit += stride;
    }
}

// I3L experts (i3l.cuh), decode and windows (T tokens x 8 slots). gate/up: unit = (slot, R rows), K = 2048, the
// next unit's slices loaded while the current one is computed; h[slot][row] = silu(g) * u as k_moe_gate_up.
constexpr int I3_R = 2;
__global__ void __launch_bounds__(128) k_gu_i3l(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                size_t rb, int M, const float* __restrict__ x,
                                                const int* __restrict__ ids, float* __restrict__ h, int nslots) {
    constexpr int R = I3_R;
    __shared__ uint32_t gT[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 5), nw = gridDim.x * 4;
    const int upr = M / R, nunits = nslots * upr;
    float xs[64];
    float back = 0.f;
    int cur_t = -1;
    int u = gw;
    if (u >= nunits) return;
    I3Slice sg[2][R], su[2][R];
    auto load = [&](I3Slice (&a)[R], I3Slice (&b)[R], int uu) {
        const int ts = uu / upr, r0 = (uu % upr) * R;
        const int e = ids[ts];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t ro = ((size_t)e * M + r0 + r) * rb;
            i3l_load<32>(Wg + ro, lane, a[r]);
            i3l_load<32>(Wu + ro, lane, b[r]);
        }
    };
    load(sg[0], su[0], u);
    while (true) {
#pragma unroll
        for (int ph = 0; ph < 2; ++ph) {
            const int nx = u + nw;
            if (nx < nunits) load(sg[ph ^ 1], su[ph ^ 1], nx);
            const int ts = u / upr, r0 = (u % upr) * R, t = ts / 8;
            if (t != cur_t) {
                back = i3l_x64(x + (size_t)t * 2048 + lane * 64, xs);
                cur_t = t;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float g = i3l_slice(sg[ph][r], gT, xs, back), uu = i3l_slice(su[ph][r], gT, xs, back);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    g += __shfl_xor_sync(0xffffffffu, g, o);
                    uu += __shfl_xor_sync(0xffffffffu, uu, o);
                }
                if (lane == 0) h[(size_t)ts * M + r0 + r] = silu(g) * uu;
            }
            u = nx;
            if (u >= nunits) return;
        }
    }
}

// down, K = 512 (L = 8): unit = (token t, 4 rows), lane = (row q = lane / 8, slice l = lane % 8); the 8 slots' slices
// are loaded together; y[t][row] = sum over slots in order of (W_e[row] . h[t*8+s]) * w[t*8+s] as k_moe_down.
__global__ void __launch_bounds__(128) k_dn_i3l(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                const float* __restrict__ h, const int* __restrict__ ids,
                                                const float* __restrict__ w, float* __restrict__ y, int nunits) {
    __shared__ uint32_t gT[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, q = lane / 8, l = lane % 8;
    const int gw = blockIdx.x * 4 + (threadIdx.x >> 5), nw = gridDim.x * 4;
    const int upr = M / 4;
    for (int u = gw; u < nunits; u += nw) {
        const int t = u / upr, r = (u % upr) * 4 + q;
        I3Slice s[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) i3l_load<8>(Wd + ((size_t)ids[t * 8 + k] * M + r) * rb, l, s[k]);
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float xs[64];
            const float back = i3l_x64(h + ((size_t)t * 8 + k) * 512 + l * 64, xs);
            float v = i3l_slice(s[k], gT, xs, back);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            acc += v * w[t * 8 + k];
        }
        if (l == 0) y[(size_t)t * M + r] = acc;
    }
}

// Project Neo round 4: I3L decode/window expert kernels with the activations of the block's token staged in shared
// memory (scaled by 2^100, or 2^40 if the token holds |x| >= 2^27; layout so a warp's 128-bit reads are conflict-free)
// instead of 64 registers per lane, so ~60 registers and 32 resident warps per SM hide the weight loads. grid =
// (blocks per token, T). Each warp takes a contiguous range of units. Same products as k_gu_i3l / k_dn_i3l (grid bytes
// as denormals times scaled activations); only the summation order differs.
constexpr int XE_NW = 16, XE_BPT = 56;

__device__ __forceinline__ void xe_stage_scale(const float* __restrict__ src, int n4, float* smax, int nw, float& sc,
                                               float& back) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    float mx = 0.f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = __ldg((const float4*)src + i);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[wi] = mx;
    __syncthreads();
    mx = smax[0];
    for (int i = 1; i < nw; ++i) mx = fmaxf(mx, smax[i]);
    const bool big = mx >= 0x1p27f;
    sc = big ? 0x1p40f : 0x1p100f;
    back = big ? 0x1p109f : 0x1p49f;
}

// 16 groups of 4 values of one I3L slice times xv(j); two sums for the two 32-value halves
template <class XF>
__device__ __forceinline__ void xe_slice2(const I3Slice& s, const uint32_t* __restrict__ gT, XF xv, float& a0, float& a1) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float4 x = xv(j);
        const uint32_t off = i3_win(s.w, 9 * j - 2) & 0x7FCu;
        const uint32_t g = *(const uint32_t*)((const uint8_t*)gT + off);
        const uint32_t m = ((j < 8 ? s.s0 : s.s1) << (j % 8)) & 0x80808080u;  // sign of value 4j+k at bit 8k+7
        float& a = j < 8 ? a0 : a1;
        a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x4880)), x.x, a);
        a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x5881)), x.y, a);
        a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x6882)), x.z, a);
        a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x7883)), x.w, a);
    }
}
__device__ __forceinline__ float xe_scale2(const I3Slice& s, float a0, float a1) {
    const float d = __half2float(__ushort_as_half((unsigned short)s.d));
    return d * (float)(1 + 2 * (s.sc & 15)) * a0 + d * (float)(1 + 2 * (s.sc >> 4)) * a1;
}

// gate/up, K = 2048: unit = (slot of token t, row); lane l takes slice l of the gate and the up row
template <int L>
__global__ void __launch_bounds__(XE_NW * 32, 2) k_xe_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                         size_t rb, int M, const float* __restrict__ x,
                                                         const int* __restrict__ ids, float* __restrict__ h,
                                                         int per_warp) {
    __shared__ uint32_t gT[512];
    __shared__ float4 xsh[16 * 32];
    __shared__ float smax[XE_NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    const float* xt = x + (size_t)t * 2048;
    float sc, back;
    xe_stage_scale(xt, 512, smax, XE_NW, sc, back);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        float4 v = __ldg((const float4*)xt + i);  // values 4i..4i+3: lane i / 16, group i % 16
        v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        xsh[(i % 16) * 32 + i / 16] = v;
    }
    __syncthreads();
    int u = (blockIdx.x * XE_NW + wi) * per_warp;
    const int uend = min(u + per_warp, 8 * M);
    for (; u < uend; ++u) {
        const int ts = t * 8 + u / M, r = u % M;
        const size_t ro = ((size_t)ids[ts] * M + r) * rb;
        I3Slice sg, su;
        const size_t co = (size_t)(lane / L) * (55 * L / 2);  // chunk of slice `lane` (L slices per chunk)
        i3l_load<L>(Wg + ro + co, lane % L, sg);
        i3l_load<L>(Wu + ro + co, lane % L, su);
        float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
        auto xv = [&](int j) { return xsh[j * 32 + lane]; };
        xe_slice2(sg, gT, xv, g0, g1);
        xe_slice2(su, gT, xv, u0, u1);
        const float vg = xe_scale2(sg, g0, g1), vu = xe_scale2(su, u0, u1);
        const bool hi = lane & 16;  // lanes < 16 sum gate, >= 16 up after the first exchange
        float keep = hi ? vu : vg;
        keep += __shfl_xor_sync(0xffffffffu, hi ? vg : vu, 16);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) keep += __shfl_xor_sync(0xffffffffu, keep, o);
        const float other = __shfl_xor_sync(0xffffffffu, keep, 16);
        if (lane == 0) h[(size_t)ts * M + r] = silu(keep * back) * (other * back);
    }
}

// down, K = 512 (I3L8): unit = row; lane = (slot pair sh = lane / 8, slice l = lane % 8): slots 2 sh, 2 sh + 1;
// y[t][row] = sum over slots of w * (W_e[row] . h[t*8+s])
__global__ void __launch_bounds__(XE_NW * 32, 2) k_xe_dn(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                         const float* __restrict__ h, const int* __restrict__ ids,
                                                         const float* __restrict__ w, float* __restrict__ y,
                                                         int per_warp) {
    __shared__ uint32_t gT[512];
    __shared__ float4 xsh[8 * 16 * 8];
    __shared__ float smax[XE_NW];
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5, sh = lane / 8, l = lane % 8;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    const float* ht = h + (size_t)t * 4096;
    float sc, back;
    xe_stage_scale(ht, 1024, smax, XE_NW, sc, back);
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        float4 v = __ldg((const float4*)ht + i);  // slot i / 128, slice (i % 128) / 16, group i % 16
        v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        xsh[((i / 128) * 16 + i % 16) * 8 + (i % 128) / 16] = v;
    }
    __syncthreads();
    float wt[2];
    const uint8_t* eb[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        wt[k] = w[t * 8 + 2 * sh + k] * back;
        eb[k] = Wd + (size_t)ids[t * 8 + 2 * sh + k] * M * rb;
    }
    int u = (blockIdx.x * XE_NW + wi) * per_warp;
    const int uend = min(u + per_warp, M);
    for (; u < uend; ++u) {
        I3Slice sl[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) i3l_load<8>(eb[k] + (size_t)u * rb, l, sl[k]);
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int s = 2 * sh + k;
            float a0 = 0.f, a1 = 0.f;
            xe_slice2(sl[k], gT, [&](int j) { return xsh[(s * 16 + j) * 8 + l]; }, a0, a1);
            acc = fmaf(xe_scale2(sl[k], a0, a1), wt[k], acc);
        }
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) y[(size_t)t * M + u] = acc;
    }
}

// Project Neo round 4: decode/window expert kernels for IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS (original layout). The
// grid bytes are used as denormals with the sign moved in by one PRMT (sign masks from a shared table), times the
// activations scaled by 2^100 (2^40 if the token holds |x| >= 2^27) and staged in shared memory; products and their
// order are those of k_moe_gate_up / k_moe_down scaled by a power of two, so h and y are bit-identical.
constexpr int XD_NW = 8, XD_BPT = 112;
// denormal dot for the IQ2 family and IQ3_XXS: grid bytes as denormals with the sign moved in by a PRMT, times
// activations scaled by 2^E (same products as dotq, scaled by 2^(E-149)); sm8 = sign-mask table (uint2 per sign
// byte, or per ksigns index): sign of weight k (k < 4) at bit 8k+7 of .x, weights 4..7 in .y
template <int T> __host__ __device__ constexpr bool xd_type() {
    return T == T_IQ2_XXS || T == T_IQ2_XS || T == T_IQ2_S || T == T_IQ3_XXS;
}
__device__ __forceinline__ uint32_t xd_spread4(uint32_t v) {
    return ((v & 1) << 7) | ((v & 2) << 14) | ((v & 4) << 21) | ((v & 8) << 28);
}
template <int T> __device__ __forceinline__ void xd_mask_load(uint2* sm8) {
    constexpr int N = T == T_IQ2_S ? 256 : 128;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const uint32_t b = T == T_IQ2_S ? (uint32_t)i : (uint32_t)ksigns_iq2xs[i];
        sm8[i] = make_uint2(xd_spread4(b & 15), xd_spread4(b >> 4));
    }
}
template <int T>
__device__ __forceinline__ void dotd(const uint8_t* __restrict__ b, int s, int lane, const float (&xv)[8], float& acc,
                                     const QTab& tb, const uint2* __restrict__ sm8) {
    const int il = lane % 4, ib = lane / 4;
    float d;
    uint32_t g0, g1, si;
    if constexpr (T == T_IQ2_XXS) {
        const block_iq2_xxs* x = (const block_iq2_xxs*)b + s;
        const uint16_t* q2 = x->qs + 4 * ib;
        const uint2 gv = ((const uint2*)tb.g)[((const uint8_t*)q2)[il]];
        const uint32_t aux32 = q2[2] | (q2[3] << 16);
        d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.25f;
        si = (aux32 >> 7 * il) & 127;
        g0 = gv.x; g1 = gv.y;
    } else if constexpr (T == T_IQ2_XS) {
        const block_iq2_xs* x = (const block_iq2_xs*)b + s;
        const uint16_t qv = x->qs[4 * ib + il];
        const uint2 gv = ((const uint2*)tb.g)[qv & 511];
        d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        si = qv >> 9;
        g0 = gv.x; g1 = gv.y;
    } else if constexpr (T == T_IQ2_S) {
        const block_iq2_s* x = (const block_iq2_s*)b + s;
        const uint2 gv = ((const uint2*)tb.g)[x->qs[4 * ib + il] | ((x->qh[ib] << (8 - 2 * il)) & 0x300)];
        d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        si = x->qs[QK_K / 8 + 4 * ib + il];
        g0 = gv.x; g1 = gv.y;
    } else {
        const block_iq3_xxs* x = (const block_iq3_xxs*)b + s;
        const uint8_t* q3 = x->qs + 8 * ib;
        const uint16_t* gas = (const uint16_t*)(x->qs + QK_K / 4) + 2 * ib;
        g0 = tb.g[q3[2 * il + 0]];
        g1 = tb.g[q3[2 * il + 1]];
        const uint32_t aux32 = gas[0] | (gas[1] << 16);
        d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.5f;
        si = (aux32 >> 7 * il) & 127;
    }
    const uint2 m = sm8[si];
    float a = 0.f;
    a = fmaf(__uint_as_float(i3l_prmt(g0, m.x, 0x4880)), xv[0], a);
    a = fmaf(__uint_as_float(i3l_prmt(g0, m.x, 0x5881)), xv[1], a);
    a = fmaf(__uint_as_float(i3l_prmt(g0, m.x, 0x6882)), xv[2], a);
    a = fmaf(__uint_as_float(i3l_prmt(g0, m.x, 0x7883)), xv[3], a);
    a = fmaf(__uint_as_float(i3l_prmt(g1, m.y, 0x4880)), xv[4], a);
    a = fmaf(__uint_as_float(i3l_prmt(g1, m.y, 0x5881)), xv[5], a);
    a = fmaf(__uint_as_float(i3l_prmt(g1, m.y, 0x6882)), xv[6], a);
    a = fmaf(__uint_as_float(i3l_prmt(g1, m.y, 0x7883)), xv[7], a);
    acc = fmaf(d, a, acc);
}

template <int TG>
__global__ void __launch_bounds__(XD_NW * 32, 2) k_xd_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                         size_t rbg, size_t rbu, int M, const float* __restrict__ x,
                                                         const int* __restrict__ ids, float* __restrict__ h,
                                                         int per_warp) {
    constexpr int RW = (sb_bytes<TG>() * 8 / 4 + 31) / 32;
    __shared__ __align__(16) uint32_t sm[XD_NW][2][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TG>()];
    __shared__ uint2 sm8[256];
    __shared__ float4 xsh[8 * 2 * 32];
    __shared__ float smax[XD_NW];
    const QTab tb = qtab_load<TG>(tabs);
    xd_mask_load<TG>(sm8);
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const float* xt = x + (size_t)t * 2048;
    float mx = 0.f;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        const float4 v = __ldg((const float4*)xt + i);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[wi] = mx;
    __syncthreads();
    mx = smax[0];
    for (int i = 1; i < XD_NW; ++i) mx = fmaxf(mx, smax[i]);
    const bool big = mx >= 0x1p27f;
    const float sc = big ? 0x1p40f : 0x1p100f, back = big ? 0x1p109f : 0x1p49f;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        float4 v = __ldg((const float4*)xt + i);
        v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        xsh[((i / 64) * 2 + i % 2) * 32 + (i % 64) / 2] = v;
    }
    __syncthreads();
    const int words = (int)(rbg / 4);
    uint32_t rg[RW], ru[RW];
    auto fetch = [&](int u) {
        const int ts = t * 8 + u / M, r = u % M;
        const int e = ids[ts];
        const uint32_t* sg = (const uint32_t*)(Wg + ((size_t)e * M + r) * rbg);
        const uint32_t* su = (const uint32_t*)(Wu + ((size_t)e * M + r) * rbu);
#pragma unroll
        for (int k = 0; k < RW; ++k) {
            const int w = lane + 32 * k;
            if (w < words) {
                rg[k] = __ldg(sg + w);
                ru[k] = __ldg(su + w);
            }
        }
    };
    int u = (blockIdx.x * XD_NW + wi) * per_warp;
    const int uend = min(u + per_warp, 8 * M);
    if (u >= uend) return;
    fetch(u);
    while (true) {
        __syncwarp();
#pragma unroll
        for (int k = 0; k < RW; ++k) {
            sm[wi][0][lane + 32 * k] = rg[k];
            sm[wi][1][lane + 32 * k] = ru[k];
        }
        __syncwarp();
        const int cur = u;
        ++u;
        if (u < uend) fetch(u);
        const int ts = t * 8 + cur / M, r = cur % M;
        float ag = 0.f, au = 0.f;
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            float xv[8];
            const float4 a = xsh[(sb * 2) * 32 + lane], b = xsh[(sb * 2 + 1) * 32 + lane];
            xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
            xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
            dotd<TG>((const uint8_t*)sm[wi][0], sb, lane, xv, ag, tb, sm8);
            dotd<TG>((const uint8_t*)sm[wi][1], sb, lane, xv, au, tb, sm8);
        }
        const bool hi = lane & 16;
        float keep = hi ? au : ag;
        keep += __shfl_xor_sync(0xffffffffu, hi ? ag : au, 16);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) keep += __shfl_xor_sync(0xffffffffu, keep, o);
        const float other = __shfl_xor_sync(0xffffffffu, keep, 16);
        if (lane == 0) {
            const float g = keep * back;
            h[(size_t)ts * M + r] = silu(g) * (other * back);
        }
        if (u >= uend) break;
    }
}

// down, K = 512, for the xd types: unit = row; the 8 slots' raw rows staged per warp in shared, h[t] scaled in
// shared ([slot][sb][half][lane] float4); same order as k_moe_down (y bit-identical: only power-of-two scaling)
template <int TD>
__global__ void __launch_bounds__(XD_NW * 32, 2) k_xd_dn(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                         const float* __restrict__ h, const int* __restrict__ ids,
                                                         const float* __restrict__ w, float* __restrict__ y,
                                                         int per_warp) {
    constexpr int RW = (sb_bytes<TD>() * 2 / 4 + 31) / 32;
    __shared__ __align__(16) uint32_t sm[XD_NW][8][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TD>()];
    __shared__ uint2 sm8[256];
    __shared__ float4 xsh[8 * 2 * 2 * 32];
    __shared__ float smax[XD_NW];
    const QTab tb = qtab_load<TD>(tabs);
    xd_mask_load<TD>(sm8);
    const int t = blockIdx.y, lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const float* ht = h + (size_t)t * 4096;
    float mx = 0.f;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        const float4 v = __ldg((const float4*)ht + i);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[wi] = mx;
    __syncthreads();
    mx = smax[0];
    for (int i = 1; i < XD_NW; ++i) mx = fmaxf(mx, smax[i]);
    const bool big = mx >= 0x1p27f;
    const float sc = big ? 0x1p40f : 0x1p100f, back = big ? 0x1p109f : 0x1p49f;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        // float4 i: slot i / 128, sb (i % 128) / 64, lane (i % 64) / 2, half i % 2
        float4 v = __ldg((const float4*)ht + i);
        v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        xsh[(((i / 128) * 2 + (i % 128) / 64) * 2 + i % 2) * 32 + (i % 64) / 2] = v;
    }
    __syncthreads();
    const int words = (int)(rb / 4);
    const uint8_t* eb[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) eb[s] = Wd + (size_t)ids[t * 8 + s] * M * rb;
    uint32_t rr[8][RW];
    auto fetch = [&](int r) {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint32_t* src = (const uint32_t*)(eb[s] + (size_t)r * rb);
#pragma unroll
            for (int k = 0; k < RW; ++k) {
                const int wd = lane + 32 * k;
                if (wd < words) rr[s][k] = __ldg(src + wd);
            }
        }
    };
    int u = (blockIdx.x * XD_NW + wi) * per_warp;
    const int uend = min(u + per_warp, M);
    if (u >= uend) return;
    fetch(u);
    while (true) {
        __syncwarp();
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int k = 0; k < RW; ++k) sm[wi][s][lane + 32 * k] = rr[s][k];
        __syncwarp();
        const int cur = u;
        ++u;
        if (u < uend) fetch(u);
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float a1 = 0.f;
#pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                float xv[8];
                const float4 p = xsh[((s * 2 + sb) * 2) * 32 + lane], q = xsh[((s * 2 + sb) * 2 + 1) * 32 + lane];
                xv[0] = p.x; xv[1] = p.y; xv[2] = p.z; xv[3] = p.w;
                xv[4] = q.x; xv[5] = q.y; xv[6] = q.z; xv[7] = q.w;
                dotd<TD>((const uint8_t*)sm[wi][s], sb, lane, xv, a1, tb, sm8);
            }
            acc += (warp_sum(a1) * back) * w[t * 8 + s];
        }
        if (lane == 0) y[(size_t)t * M + cur] = acc;
        if (u >= uend) break;
    }
}

// Expert kernels for windows of several tokens, grouped by expert: a tile lists the (token, slot) pairs routed to one
// expert (up to 16). Work unit = (tile, row): the row is staged once into shared memory, each 8-value group is
// dequantized once (dq8t, exact) and multiplied with every pair's activations. Rows of one expert are thus read and
// decoded once per window instead of once per token.
constexpr int GGW = 8;  // warps per block
constexpr int GMAXP = 16;

template <int TG>
__global__ void __launch_bounds__(GGW * 32) k_moe_gate_up_g(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                          size_t rbg, int M, const float* __restrict__ x,
                                                          const int* __restrict__ pairs, const int* __restrict__ toks,
                                                          const GTile* __restrict__ tiles, const int* __restrict__ ntiles,
                                                          float* __restrict__ eg, float* __restrict__ eu) {
    constexpr int RW = (sb_bytes<TG>() * 8 / 4 + 31) / 32;
    __shared__ __align__(16) uint32_t sm[GGW][2][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TG>() > 0 ? qtab_words<TG>() : 1];
    const QTab tb = qtab_load<TG>(tabs);
    __syncthreads();
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const int words = (int)(rbg / 4);
    const int nunits = *ntiles * M;
    for (int u = blockIdx.x * GGW + wi; u < nunits; u += gridDim.x * GGW) {
        const GTile tl = tiles[u / M];
        const int r = u % M;
        const uint32_t* sg = (const uint32_t*)(Wg + ((size_t)tl.e * M + r) * rbg);
        const uint32_t* su = (const uint32_t*)(Wu + ((size_t)tl.e * M + r) * rbg);
        __syncwarp();
        for (int w = lane; w < words; w += 32) {
            sm[wi][0][w] = __ldg(sg + w);
            sm[wi][1][w] = __ldg(su + w);
        }
        __syncwarp();
        float ag[GMAXP], au[GMAXP];
#pragma unroll
        for (int p = 0; p < GMAXP; ++p) ag[p] = au[p] = 0.f;
        for (int sb = 0; sb < 8; ++sb) {
            float vg[8], vu[8];
            dq8t<TG>((const uint8_t*)sm[wi][0], sb, lane, vg, tb);
            dq8t<TG>((const uint8_t*)sm[wi][1], sb, lane, vu, tb);
#pragma unroll
            for (int p = 0; p < GMAXP; ++p) {
                if (p >= tl.cnt) break;
                const float4* xp = (const float4*)(x + (size_t)toks[tl.start + p] * 2048 + sb * 256 + lane * 8);
                const float4 a = __ldg(xp), b = __ldg(xp + 1);
                const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ag[p] = fmaf(vg[i], xv[i], ag[p]);
                    au[p] = fmaf(vu[i], xv[i], au[p]);
                }
            }
        }
#pragma unroll
        for (int p = 0; p < GMAXP; ++p) {
            if (p >= tl.cnt) break;
            const float g = warp_sum(ag[p]), uu = warp_sum(au[p]);
            if (lane == 0) {
                const int pr = pairs[tl.start + p];
                eg[(size_t)pr * M + r] = g;
                eu[(size_t)pr * M + r] = uu;
            }
        }
    }
}

// unit = (tile, row r): yp[pair][r] = Wd_e[r] . h[pair] for the tile's pairs; K = 512
template <int TD>
__global__ void __launch_bounds__(GGW * 32) k_moe_down_g(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                       const float* __restrict__ h, const int* __restrict__ pairs,
                                                       const GTile* __restrict__ tiles, const int* __restrict__ ntiles,
                                                       float* __restrict__ yp) {
    constexpr int RW = (sb_bytes<TD>() * 2 / 4 + 31) / 32;
    __shared__ __align__(16) uint32_t sm[GGW][RW * 32];
    __shared__ __align__(16) uint32_t tabs[qtab_words<TD>() > 0 ? qtab_words<TD>() : 1];
    const QTab tb = qtab_load<TD>(tabs);
    __syncthreads();
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const int words = (int)(rb / 4);
    const int nunits = *ntiles * M;
    for (int u = blockIdx.x * GGW + wi; u < nunits; u += gridDim.x * GGW) {
        const GTile tl = tiles[u / M];
        const int r = u % M;
        const uint32_t* src = (const uint32_t*)(Wd + ((size_t)tl.e * M + r) * rb);
        __syncwarp();
        for (int w = lane; w < words; w += 32) sm[wi][w] = __ldg(src + w);
        __syncwarp();
        float a[GMAXP];
#pragma unroll
        for (int p = 0; p < GMAXP; ++p) a[p] = 0.f;
#pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            float v[8];
            dq8t<TD>((const uint8_t*)sm[wi], sb, lane, v, tb);
#pragma unroll
            for (int p = 0; p < GMAXP; ++p) {
                if (p >= tl.cnt) break;
                const float4* xp = (const float4*)(h + (size_t)pairs[tl.start + p] * 512 + sb * 256 + lane * 8);
                const float4 q0 = xp[0], q1 = xp[1];
                const float xv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) a[p] = fmaf(v[i], xv[i], a[p]);
            }
        }
#pragma unroll
        for (int p = 0; p < GMAXP; ++p) {
            if (p >= tl.cnt) break;
            const float s = warp_sum(a[p]);
            if (lane == 0) yp[(size_t)pairs[tl.start + p] * M + r] = s;
        }
    }
}

template <int TG>
void launch_gate_up_g(const DW& g, const DW& u, const float* x, const int* pairs, const int* toks, const GTile* tiles,
                      const int* ntiles, int max_tiles, float* eg, float* eu, cudaStream_t st) {
    if (u.type != g.type || g.K != 2048 || g.row_bytes % 4) throw std::runtime_error("moe grouped: gate/up");
    const int blocks = std::min(56 * 4, (max_tiles * (int)g.M + GGW - 1) / GGW);
    k_moe_gate_up_g<TG><<<blocks, GGW * 32, 0, st>>>(g.d, u.d, g.row_bytes, (int)g.M, x, pairs, toks, tiles, ntiles, eg,
                                                    eu);
}
template <int TD>
void launch_down_g(const DW& d, const float* h, const int* pairs, const GTile* tiles, const int* ntiles, int max_tiles,
                   float* yp, cudaStream_t st) {
    if (d.K != 512 || d.row_bytes % 4) throw std::runtime_error("moe grouped: down");
    const int blocks = std::min(56 * 4, (max_tiles * (int)d.M + GGW - 1) / GGW);
    k_moe_down_g<TD><<<blocks, GGW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, pairs, tiles, ntiles, yp);
}

// Shared expert in two launches. k_shared_gu: warps 0..M-1 of token t compute h[t][r] = silu(Wg[r].x) * (Wu[r].x);
// the extra warp computes sg[t] = w_sg . x (fp32 weights). k_shared_down: out[t][i] = moe[t][i] + (Wd[i] . h[t]) *
// sigmoid(sg[t]), the ffn_combine of before, in the same order.
template <int TS>
__global__ void __launch_bounds__(128) k_shared_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                  size_t rb, int K, int M, const float* __restrict__ wsg,
                                                  const float* __restrict__ x, float* __restrict__ h,
                                                  float* __restrict__ sg) {
    __shared__ __align__(16) uint32_t tabs[qtab_words<TS>() > 0 ? qtab_words<TS>() : 1];
    const QTab tb = qtab_load<TS>(tabs);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int t = blockIdx.y;
    const float* xt = x + (size_t)t * K;
    if (r > M) return;
    if (r == M) {  // the shared expert's scalar gate
        float a = 0.f;
        for (int k = lane * 4; k < K; k += 128) {
            const float4 wv = __ldg((const float4*)(wsg + k)), xv = __ldg((const float4*)(xt + k));
            a = fmaf(wv.x, xv.x, a);
            a = fmaf(wv.y, xv.y, a);
            a = fmaf(wv.z, xv.z, a);
            a = fmaf(wv.w, xv.w, a);
        }
        a = warp_sum(a);
        if (lane == 0) sg[t] = a;
        return;
    }
    const uint8_t* rg = Wg + (size_t)r * rb;
    const uint8_t* ru = Wu + (size_t)r * rb;
    float ag[1] = {0.f}, au[1] = {0.f};
    for (int sb = 0; sb < K / 256; ++sb) {
        float xv[1][8];
        const float4* xp = (const float4*)(xt + sb * 256 + lane * 8);
        const float4 a = __ldg(xp), b = __ldg(xp + 1);
        xv[0][0] = a.x; xv[0][1] = a.y; xv[0][2] = a.z; xv[0][3] = a.w;
        xv[0][4] = b.x; xv[0][5] = b.y; xv[0][6] = b.z; xv[0][7] = b.w;
        dotq<TS, 1>(rg, sb, lane, xv, ag, tb);
        dotq<TS, 1>(ru, sb, lane, xv, au, tb);
    }
    const float g = warp_sum(ag[0]), u = warp_sum(au[0]);
    if (lane == 0) h[(size_t)t * M + r] = silu(g) * u;
}

template <int TS>
__global__ void __launch_bounds__(128) k_shared_down(const uint8_t* __restrict__ Wd, size_t rb, int K, int M,
                                                    const float* __restrict__ h, const float* __restrict__ sg,
                                                    float* __restrict__ moe) {
    __shared__ __align__(16) uint32_t tabs[qtab_words<TS>() > 0 ? qtab_words<TS>() : 1];
    const QTab tb = qtab_load<TS>(tabs);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int t = blockIdx.y;
    if (i >= M) return;
    const float* ht = h + (size_t)t * K;
    const uint8_t* row = Wd + (size_t)i * rb;
    float a[1] = {0.f};
    for (int sb = 0; sb < K / 256; ++sb) {
        float xv[1][8];
        const float4* xp = (const float4*)(ht + sb * 256 + lane * 8);
        const float4 p = xp[0], q = xp[1];
        xv[0][0] = p.x; xv[0][1] = p.y; xv[0][2] = p.z; xv[0][3] = p.w;
        xv[0][4] = q.x; xv[0][5] = q.y; xv[0][6] = q.z; xv[0][7] = q.w;
        dotq<TS, 1>(row, sb, lane, xv, a, tb);
    }
    const float d = warp_sum(a[0]);
    if (lane == 0) moe[(size_t)t * M + i] += d * sigm(sg[t]);
}

// Q8L shared expert (q8l.cuh). gate/up: warp per row, all NCH chunks of both rows loaded first; warp M computes the
// scalar gate as k_shared_gu. down: R rows per warp.
template <int NCH>
__global__ void __launch_bounds__(128) k_q8l_shared_gu(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                      size_t rb, int M, const float* __restrict__ wsg,
                                                      const float* __restrict__ x, float* __restrict__ h,
                                                      float* __restrict__ sg, const float* __restrict__ wr = nullptr,
                                                      float* __restrict__ rlog = nullptr, int NR = 0) {
    constexpr int K = 512 * NCH;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int t = blockIdx.y;
    const float* xt = x + (size_t)t * K;
    if (r > M + NR) return;
    if (r > M) {  // router row r - M - 1 (fp32 weights), same lane pattern as the scalar gate
        const float* w = wr + (size_t)(r - M - 1) * K;
        float a = 0.f;
#pragma unroll 4
        for (int k = lane * 4; k < K; k += 128) {
            const float4 wv = __ldg((const float4*)(w + k)), xv = __ldg((const float4*)(xt + k));
            a = fmaf(wv.x, xv.x, a);
            a = fmaf(wv.y, xv.y, a);
            a = fmaf(wv.z, xv.z, a);
            a = fmaf(wv.w, xv.w, a);
        }
        a = warp_sum(a);
        if (lane == 0) rlog[(size_t)t * NR + (r - M - 1)] = a;
        return;
    }
    if (r == M) {
        float a = 0.f;
        for (int k = lane * 4; k < K; k += 128) {
            const float4 wv = __ldg((const float4*)(wsg + k)), xv = __ldg((const float4*)(xt + k));
            a = fmaf(wv.x, xv.x, a);
            a = fmaf(wv.y, xv.y, a);
            a = fmaf(wv.z, xv.z, a);
            a = fmaf(wv.w, xv.w, a);
        }
        a = warp_sum(a);
        if (lane == 0) sg[t] = a;
        return;
    }
    Q8Lw wg[NCH], wu[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
        q8l_load(Wg + (size_t)r * rb, c, lane, wg[c]);
        q8l_load(Wu + (size_t)r * rb, c, lane, wu[c]);
    }
    float ag = 0.f, au = 0.f;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
        float xv[16];
        q8l_x(xt, c, lane, false, xv);
        ag += q8l_dot(wg[c], xv);
        au += q8l_dot(wu[c], xv);
    }
    const float g = warp_sum(ag), u = warp_sum(au);
    if (lane == 0) h[(size_t)t * M + r] = silu(g) * u;
}

template <int NCH, int R>
__global__ void __launch_bounds__(128) k_q8l_shared_down(const uint8_t* __restrict__ Wd, size_t rb, int M,
                                                        const float* __restrict__ h, const float* __restrict__ sg,
                                                        float* __restrict__ moe) {
    constexpr int K = 512 * NCH;
    const int lane = threadIdx.x & 31;
    const int i0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    const int t = blockIdx.y;
    if (i0 >= M) return;
    const float* ht = h + (size_t)t * K;
    Q8Lw w[NCH][R];
#pragma unroll
    for (int c = 0; c < NCH; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) q8l_load(Wd + (size_t)min(i0 + r, M - 1) * rb, c, lane, w[c][r]);
    float a[R];
#pragma unroll
    for (int r = 0; r < R; ++r) a[r] = 0.f;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
        float xv[16];
        q8l_x(ht, c, lane, false, xv);
#pragma unroll
        for (int r = 0; r < R; ++r) a[r] += q8l_dot(w[c][r], xv);
    }
    const float gate = sigm(sg[t]);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float s = warp_sum(a[r]);
        if (lane == 0 && i0 + r < M) moe[(size_t)t * M + i0 + r] += s * gate;
    }
}

// One extra block runs the exact router_topk for each token concurrently with the 128 shared-down
// blocks (M rows, R=2, 8 warps). shared_down writes the shared contribution into moe; moe_down then
// accumulates the expert sum on top (same fp32 addition per element, commuted).
__global__ void __launch_bounds__(256) k_router_topk_shared_down(
    const float* __restrict__ logits, int* __restrict__ ids, float* __restrict__ w,
    const uint8_t* __restrict__ Wd, size_t rb, int M, const float* __restrict__ h,
    const float* __restrict__ sg, float* __restrict__ moe, int n_expert, int n_used, int nb) {
    __shared__ float red[8];
    __shared__ float cp[64];
    __shared__ int ce[64];
    __shared__ float selw[8];
    const int t = blockIdx.y;
    if (blockIdx.x < nb) {
        const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
        const int i0 = (blockIdx.x * 8 + wi) * 2;
        if (i0 >= M) return;
        const float* ht = h + (size_t)t * 512;
        Q8Lw ww[2];
        q8l_load(Wd + (size_t)min(i0, M - 1) * rb, 0, lane, ww[0]);
        q8l_load(Wd + (size_t)min(i0 + 1, M - 1) * rb, 0, lane, ww[1]);
        float xv[16];
        q8l_x(ht, 0, lane, false, xv);
        float a0 = q8l_dot(ww[0], xv), a1 = q8l_dot(ww[1], xv);
        a0 = warp_sum(a0);
        a1 = warp_sum(a1);
        const float gate = sigm(sg[t]);
        if (lane == 0) {
            if (i0 < M) moe[(size_t)t * M + i0] = a0 * gate;
            if (i0 + 1 < M) moe[(size_t)t * M + i0 + 1] = a1 * gate;
        }
        return;
    }
    const int e = threadIdx.x, lane = e & 31, wp = e >> 5;
    const float x = logits[(size_t)t * n_expert + e];
    float mx = warp_max(x);
    if (lane == 0) red[wp] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    const float ex = expf(x - mx);
    float s = warp_sum(ex);
    if (lane == 0) red[wp] = s;
    __syncthreads();
    s = red[0];
    for (int i = 1; i < 8; ++i) s += red[i];
    const float pe = ex * (1.0f / s);
    int lr = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float q = __shfl_sync(0xffffffffu, pe, j);
        lr += (q > pe) || (q == pe && j < lane);
    }
    if (lr < 8) {
        cp[wp * 8 + lr] = pe;
        ce[wp * 8 + lr] = e;
    }
    __syncthreads();
    if (e < 64) {
        const float v = cp[e];
        const int ie = ce[e];
        int rank = 0;
#pragma unroll 16
        for (int j = 0; j < 64; ++j) {
            const float q = cp[j];
            const int iq = ce[j];
            rank += (q > v) || (q == v && iq < ie);
        }
        if (rank < n_used) {
            selw[rank] = v;
            ids[t * n_used + rank] = ie;
        }
    }
    __syncthreads();
    if (e < n_used) {
        float sum = 0.f;
        for (int k = 0; k < n_used; ++k) sum += selw[k];
        sum = fmaxf(sum, 6.103515625e-5f);
        w[t * n_used + e] = selw[e] / sum;
    }
}


template <int TS>
void launch_shared(const DW& g, const DW& u, const DW& d, const float* wsg, const float* x, float* h, float* sg,
                   float* moe, int T, cudaStream_t st) {
    if (u.type != g.type || d.type != g.type || g.K % 256 || d.K % 256) throw std::runtime_error("shared expert shapes");
    if constexpr (TS == T_Q8L) {
        static const int on = env_int("SOLO_Q8L_MV", 1);
        if (on && g.K == 2048 && d.K == 512 && d.M % 4 == 0) {
            k_q8l_shared_gu<4><<<dim3((unsigned)((g.M + 1 + 3) / 4), (unsigned)T), 128, 0, st>>>(
                g.d, u.d, g.row_bytes, (int)g.M, wsg, x, h, sg);
            k_q8l_shared_down<1, 2><<<dim3((unsigned)((d.M + 7) / 8), (unsigned)T), 128, 0, st>>>(
                d.d, d.row_bytes, (int)d.M, h, sg, moe);
            return;
        }
    }
    k_shared_gu<TS><<<dim3((unsigned)((g.M + 1 + 3) / 4), (unsigned)T), 128, 0, st>>>(g.d, u.d, g.row_bytes, (int)g.K,
                                                                                    (int)g.M, wsg, x, h, sg);
    k_shared_down<TS><<<dim3((unsigned)((d.M + 3) / 4), (unsigned)T), 128, 0, st>>>(d.d, d.row_bytes, (int)d.K,
                                                                                  (int)d.M, h, sg, moe);
}

// hc mixer tail in one launch: lo = silu(li[:256] / hc) per token (block prologue), inject = li[256:260] / hc; then a
// warp per column i computes the hc up-projection rows i + s*n_embd (s = 0..3) and writes
// mixed[t][i] = (sum_s xn[t][s][i] * sigmoid(gate_s)) / hc, as hc_lo + matvec + hc_mix did in three launches.
template <int TU>
__global__ void __launch_bounds__(512) k_hc_up_mix(const uint8_t* __restrict__ Wup, size_t rb, const float* __restrict__ part,
                                                  int P, int nr, int has_inject, const float* __restrict__ xn,
                                                  float* __restrict__ mixed, float* __restrict__ inject, int n_embd) {
    __shared__ __align__(16) uint32_t tabs[qtab_words<TU>() > 0 ? qtab_words<TU>() : 1];
    __shared__ __align__(16) float lo[256];
    const QTab tb = qtab_load<TU>(tabs);
    const int t = blockIdx.y;
    // li = the down projection, summed over its split-K parts in order
    auto li = [&](int j) {
        float v = 0.f;
        for (int p = 0; p < P; ++p) v += part[((size_t)p * gridDim.y + t) * nr + j];
        return v;
    };
    for (int j = threadIdx.x; j < 256; j += blockDim.x) lo[j] = silu(li(j) * 0.25f);
    if (has_inject && blockIdx.x == 0 && threadIdx.x < 4)
        inject[t * 4 + threadIdx.x] = li(256 + threadIdx.x) * 0.25f;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 16 + (threadIdx.x >> 5);
    if (i >= n_embd) return;
    float xv[1][8];
    {
        const float4 a = *(const float4*)(lo + lane * 8), b = *(const float4*)(lo + lane * 8 + 4);
        xv[0][0] = a.x; xv[0][1] = a.y; xv[0][2] = a.z; xv[0][3] = a.w;
        xv[0][4] = b.x; xv[0][5] = b.y; xv[0][6] = b.z; xv[0][7] = b.w;
    }
    float g[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a1[1] = {0.f};
        dotq<TU, 1>(Wup + (size_t)(s * n_embd + i) * rb, 0, lane, xv, a1, tb);
        g[s] = warp_sum(a1[0]);
    }
    if (lane == 0) {
        const size_t b = (size_t)t * 4 * n_embd + i;
        float acc = xn[b] * sigm(g[0]);
        for (int s = 1; s < 4; ++s) acc += xn[b + s * n_embd] * sigm(g[s]);
        mixed[(size_t)t * n_embd + i] = acc * 0.25f;
    }
}

// Q8L version of k_hc_up_mix: 8 warps x 2 columns per block; a half-warp reads one 256-value row (lanes 16-31 the rows
// s = 1, 3, lanes 0-15 s = 0, 2). The weight loads are issued before the prologue computes lo.
__global__ void __launch_bounds__(256) k_q8l_hc_up_mix(const uint8_t* __restrict__ Wup, size_t rb, const float* __restrict__ part,
                                                       int P, int nr, int has_inject, const float* __restrict__ xn,
                                                       float* __restrict__ mixed, float* __restrict__ inject, int n_embd) {
    __shared__ __align__(16) float lo[256];
    const int t = blockIdx.y, lane = threadIdx.x & 31, hf = lane >> 4;
    const int i0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
    Q8Lw w[2][2];
#pragma unroll
    for (int cc = 0; cc < 2; ++cc)
#pragma unroll
        for (int k = 0; k < 2; ++k)
            q8l_load256(Wup + (size_t)((hf + 2 * k) * n_embd + min(i0 + cc, n_embd - 1)) * rb, lane, w[cc][k]);
    auto li = [&](int j) {
        float v = 0.f;
        for (int p = 0; p < P; ++p) v += part[((size_t)p * gridDim.y + t) * nr + j];
        return v;
    };
    lo[threadIdx.x] = silu(li(threadIdx.x) * 0.25f);
    if (has_inject && blockIdx.x == 0 && threadIdx.x < 4) inject[t * 4 + threadIdx.x] = li(256 + threadIdx.x) * 0.25f;
    __syncthreads();
    float xv[16];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float4 v = *(const float4*)(lo + 16 * (lane & 15) + 4 * k);
        xv[4 * k] = v.x; xv[4 * k + 1] = v.y; xv[4 * k + 2] = v.z; xv[4 * k + 3] = v.w;
    }
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        float g0 = q8l_dot(w[cc][0], xv), g1 = q8l_dot(w[cc][1], xv);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            g0 += __shfl_xor_sync(0xffffffffu, g0, o);
            g1 += __shfl_xor_sync(0xffffffffu, g1, o);
        }
        const float o0 = __shfl_xor_sync(0xffffffffu, g0, 16), o1 = __shfl_xor_sync(0xffffffffu, g1, 16);
        const int i = i0 + cc;
        if (lane == 0 && i < n_embd) {
            const float gs[4] = {g0, o0, g1, o1};
            const size_t b = (size_t)t * 4 * n_embd + i;
            float acc = xn[b] * sigm(gs[0]);
            for (int s = 1; s < 4; ++s) acc += xn[b + s * n_embd] * sigm(gs[s]);
            mixed[(size_t)t * n_embd + i] = acc * 0.25f;
        }
    }
}

template <int TU>
void launch_hc_up_mix(const DW& up, const float* part, int P, int nr, bool has_inject, const float* xn, float* mixed,
                      float* inject, int T, int n_embd, cudaStream_t st) {
    if (up.K != 256 || up.M != 4 * n_embd) throw std::runtime_error("hc up: shape");
    if constexpr (TU == T_Q8L) {
        static const int on = env_int("SOLO_Q8L_MV", 1);
        if (on) {
            k_q8l_hc_up_mix<<<dim3((unsigned)((n_embd + 15) / 16), (unsigned)T), 256, 0, st>>>(
                up.d, up.row_bytes, part, P, nr, has_inject ? 1 : 0, xn, mixed, inject, n_embd);
            return;
        }
    }
    k_hc_up_mix<TU><<<dim3((unsigned)((n_embd + 15) / 16), (unsigned)T), 512, 0, st>>>(up.d, up.row_bytes, part, P, nr,
                                                                                    has_inject ? 1 : 0, xn, mixed,
                                                                                    inject, n_embd);
}

__global__ void k_silu_mul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu(g[i]) * u[i];
}

__global__ void k_ffn_combine(float* __restrict__ moe, const float* __restrict__ sh, const float* __restrict__ sg,
                              int n_embd) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    moe[(size_t)t * n_embd + i] += sh[(size_t)t * n_embd + i] * sigm(sg[t]);
}

// ---------------------------------------------------------------- PLE

// per (t, s): gate = sigmoid(sgn(sc) sqrt(max(|sc|, 1e-6))), sc = <rms(key_s) nk_s, rms(res_s) nq_s> / sqrt(n_embd);
// A = value * gate (gated value), B = rms(A) * nc_s (conv input)
__global__ void k_ple_gate(const float* __restrict__ res, const float* __restrict__ key, const float* __restrict__ value,
                           const float* __restrict__ nk, const float* __restrict__ nq, const float* __restrict__ nc,
                           float* __restrict__ A, float* __restrict__ B, int n_embd, int hc, float eps) {
    const int ts = blockIdx.x;
    const int t = ts / hc, s = ts % hc;
    const float* kr = key + (size_t)ts * n_embd;
    const float* xr = res + (size_t)ts * n_embd;
    float sk = 0.f, sx = 0.f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        sk += kr[i] * kr[i];
        sx += xr[i] * xr[i];
    }
    sk = block_sum(sk);
    sx = block_sum(sx);
    const float ck = rsqrtf(sk / n_embd + eps), cx = rsqrtf(sx / n_embd + eps);
    float dot = 0.f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x)
        dot += ((kr[i] * ck) * nk[s * n_embd + i]) * ((xr[i] * cx) * nq[s * n_embd + i]);
    dot = block_sum(dot);
    const float sc = dot * (1.0f / sqrtf((float)n_embd));
    const float mag = sqrtf(fminf(fmaxf(fabsf(sc), 1e-6f), INFINITY));
    const float sgn = sc > 0.f ? 1.f : (sc < 0.f ? -1.f : 0.f);
    const float gate = sigm(sgn * mag);
    const float* vr = value + (size_t)t * n_embd;
    float sa = 0.f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float a = vr[i] * gate;
        A[(size_t)ts * n_embd + i] = a;
        sa += a * a;
    }
    sa = block_sum(sa);
    const float ca = rsqrtf(sa / n_embd + eps);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x)
        B[(size_t)ts * n_embd + i] = (A[(size_t)ts * n_embd + i] * ca) * nc[s * n_embd + i];
}

// out[c][t] = silu(sum_k w[c][k] x[c][t + k*dil]) over x = [hist(HIST) | B(T)]; res += A + out; hist <- last HIST
template <int KERN, int DIL>
__global__ void k_ple_conv(float* __restrict__ res, const float* __restrict__ A, const float* __restrict__ B,
                           const float* __restrict__ w, float* __restrict__ hist, int T, int C, int commit) {
    constexpr int HIST = (KERN - 1) * DIL;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float wk[KERN];
#pragma unroll
    for (int k = 0; k < KERN; ++k) wk[k] = w[c * KERN + k];
    auto xpad = [&](int j) -> float { return j < HIST ? hist[(size_t)j * C + c] : B[(size_t)(j - HIST) * C + c]; };
    for (int t = 0; t < T; ++t) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < KERN; ++k) a += wk[k] * xpad(t + k * DIL);
        const float o = silu(a);
        if (res) res[(size_t)t * C + c] += A[(size_t)t * C + c] + o;
    }
    if (!commit) return;
    float nh[HIST];
#pragma unroll
    for (int j = 0; j < HIST; ++j) nh[j] = xpad(T + j);
#pragma unroll
    for (int j = 0; j < HIST; ++j) hist[(size_t)j * C + c] = nh[j];
}

// Test: round the activations to q8_1 (int8 per 32-value block, fp16 scale), as llama.cpp's
// mul_mat_vec_q does, then write them back in f32. Emulates the reference's activation precision.
__global__ void k_q8_round(float* __restrict__ x, int K) {
    const int b = blockIdx.x, t = blockIdx.y;
    float* p = x + (size_t)t * K + (size_t)b * 32;
    const int lane = threadIdx.x;
    const float v = p[lane];
    const float amax = warp_max(fabsf(v));
    const float d = __half2float(__float2half(amax / 127.0f));
    const float q = d > 0.f ? roundf(v / d) : 0.f;
    p[lane] = d * fminf(fmaxf(q, -127.f), 127.f);
}

__global__ void k_bf16_f32(const uint16_t* __restrict__ s, float* __restrict__ d, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __half2float(__ushort_as_half(s[i]));
}

#include "d2k.cuh"

template <int TG>
void launch_gate_up_u(const DW& g, const DW& u, const float* x, const int* ids, float* h, int T, int n_used,
                      cudaStream_t st) {
    if (u.type != g.type || g.K != 2048 || g.row_bytes % 4)
        throw std::runtime_error("moe: gate/up experts: one type, K = 2048, 4-byte rows");
    if constexpr (xd_type<TG>()) {
        static const int xd = env_int("SOLO_XD", 1);
        if (xd && n_used == 8) {
            const int per = (8 * (int)g.M + XD_BPT * XD_NW - 1) / (XD_BPT * XD_NW);
            k_xd_gu<TG><<<dim3(XD_BPT, T), XD_NW * 32, 0, st>>>(g.d, u.d, g.row_bytes, u.row_bytes, (int)g.M, x, ids,
                                                                 h, per);
            return;
        }
    }
    if constexpr (TG == T_IQ4_XS) {
        if (g.row_bytes == (size_t)(8 * sb_bytes<TG>()) && u.row_bytes == g.row_bytes) {
            const int nunits = (int)g.M * T * n_used;
            const int blocks = std::min(MOE_BLOCKS, (nunits + SGW - 1) / SGW);
            k_moe_gate_up_v<TG><<<blocks, SGW * 32, 0, st>>>(g.d, u.d, g.row_bytes, u.row_bytes, (int)g.M, x, ids, h,
                                                             n_used, nunits);
            return;
        }
    }
    const int nunits = (int)g.M * T * n_used;
    const int blocks = std::min(MOE_BLOCKS, (nunits + SGW - 1) / SGW);
    k_moe_gate_up<TG><<<blocks, SGW * 32, 0, st>>>(g.d, u.d, g.row_bytes, u.row_bytes, (int)g.M, x, ids, h,
                                                  n_used, nunits);
}
template <int TD>
void launch_down(const DW& d, const float* h, const int* ids, const float* w, float* y, int T, int n_used,
                 cudaStream_t st, bool accum) {
    if (d.K != 512 || d.row_bytes % 4 || n_used != 8) throw std::runtime_error("moe: down experts: K = 512, top-8");
    if constexpr (xd_type<TD>()) {
        static const int xd = env_int("SOLO_XD", 1);
        if (xd) {
            const int per = ((int)d.M + XD_BPT * XD_NW - 1) / (XD_BPT * XD_NW);
            k_xd_dn<TD><<<dim3(XD_BPT, T), XD_NW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, per);
            return;
        }
    }
    if constexpr (TD == T_Q4_K || TD == T_IQ4_XS) {
        if (d.row_bytes == (size_t)(2 * sb_bytes<TD>())) {
            static const int rsel = env_int("SOLO_MOE_R", 1);
            static const int bcap = env_int("SOLO_MOE_DN_BLOCKS", 256);
            if (rsel == 1) {
                const int units = (int)d.M * T;
                const int blocks = std::min(bcap, (units + SGW - 1) / SGW);
                k_moe_down_s<TD, 1><<<blocks, SGW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, units,
                                                                 (int)d.M, accum);
                return;
            }
            if (rsel == 2 && d.M % 2 == 0) {
                const int ntiles = (int)d.M / 2, units = ntiles * T;
                const int blocks = std::min(bcap, (units + SGW - 1) / SGW);
                k_moe_down_s<TD, 2><<<blocks, SGW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, units,
                                                                 ntiles, accum);
                return;
            }
            if (rsel == 4 && d.M % 4 == 0) {
                const int ntiles = (int)d.M / 4, units = ntiles * T;
                const int blocks = std::min(bcap, (units + SGW - 1) / SGW);
                k_moe_down_s<TD, 4><<<blocks, SGW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, units,
                                                                 ntiles, accum);
                return;
            }
        }
    }
    if (accum) throw std::runtime_error("moe_down: accumulate unsupported for this layout");
    const int nunits = (int)d.M * T;
    const int blocks = std::min(MOE_BLOCKS, (nunits + SGW - 1) / SGW);
    k_moe_down<TD><<<blocks, SGW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, nunits);
}
}  // namespace

#define SOLO_TYPE_SWITCH(t, F, ...)                                                              \
    switch (t) {                                                                                 \
        case T_F32: F<T_F32>(__VA_ARGS__); break;                                                \
        case T_BF16: F<T_BF16>(__VA_ARGS__); break;                                              \
        case T_Q4_0: F<T_Q4_0>(__VA_ARGS__); break;                                              \
        case T_Q8_0: F<T_Q8_0>(__VA_ARGS__); break;                                              \
        case T_Q8L: F<T_Q8L>(__VA_ARGS__); break;                                                \
        case T_Q4_K: F<T_Q4_K>(__VA_ARGS__); break;                                              \
        case T_Q5_K: F<T_Q5_K>(__VA_ARGS__); break;                                              \
        case T_Q6_K: F<T_Q6_K>(__VA_ARGS__); break;                                              \
        case T_IQ2_XXS: F<T_IQ2_XXS>(__VA_ARGS__); break;                                        \
        case T_IQ2_XS: F<T_IQ2_XS>(__VA_ARGS__); break;                                          \
        case T_IQ2_S: F<T_IQ2_S>(__VA_ARGS__); break;                                            \
        case T_IQ3_XXS: F<T_IQ3_XXS>(__VA_ARGS__); break;                                        \
        case T_IQ3_S: F<T_IQ3_S>(__VA_ARGS__); break;                                            \
        case T_IQ4_XS: F<T_IQ4_XS>(__VA_ARGS__); break;                                          \
        case T_IQ1_M: F<T_IQ1_M>(__VA_ARGS__); break;                                            \
        default: throw std::runtime_error(fmt("unsupported expert type %u", (unsigned)t));       \
    }

#define SOLO_QTYPE_SWITCH(t, F, ...)                                                             \
    switch (t) {                                                                                 \
        case T_Q4_0: F<T_Q4_0>(__VA_ARGS__); break;                                              \
        case T_Q8_0: F<T_Q8_0>(__VA_ARGS__); break;                                              \
        case T_Q8L: F<T_Q8L>(__VA_ARGS__); break;                                                \
        case T_Q4_K: F<T_Q4_K>(__VA_ARGS__); break;                                              \
        case T_Q5_K: F<T_Q5_K>(__VA_ARGS__); break;                                              \
        case T_Q6_K: F<T_Q6_K>(__VA_ARGS__); break;                                              \
        case T_IQ2_XXS: F<T_IQ2_XXS>(__VA_ARGS__); break;                                        \
        case T_IQ2_XS: F<T_IQ2_XS>(__VA_ARGS__); break;                                          \
        case T_IQ2_S: F<T_IQ2_S>(__VA_ARGS__); break;                                            \
        case T_IQ3_XXS: F<T_IQ3_XXS>(__VA_ARGS__); break;                                        \
        case T_IQ3_S: F<T_IQ3_S>(__VA_ARGS__); break;                                            \
        case T_IQ4_XS: F<T_IQ4_XS>(__VA_ARGS__); break;                                          \
        case T_IQ1_M: F<T_IQ1_M>(__VA_ARGS__); break;                                            \
        default: throw std::runtime_error(fmt("unsupported expert type %u", (unsigned)t));       \
    }

void hc_init(const float* x0, float* res, int T, int n_embd, int hc, cudaStream_t st) {
    k_hc_init<<<dim3(8, T), 256, 0, st>>>(x0, res, n_embd, hc);
}
void hc_norm(const float* res, const float* w, float* xn, int T, int n_embd, int hc, float eps, cudaStream_t st) {
    if (hc != 4) throw std::runtime_error("hc_norm: hc must be 4");
    k_hc_norm<<<T * hc, 512, 0, st>>>(res, w, xn, n_embd, eps);
}
void hc_lo(const float* li, int ld, int n_lo, int hc, bool has_inject, float* lo, float* inject, int T,
           cudaStream_t st) {
    k_hc_lo<<<dim3((n_lo + hc + 127) / 128, T), 128, 0, st>>>(li, ld, n_lo, hc, has_inject, lo, inject);
}
void hc_mix(const float* xn, const float* gate, float* mixed, int T, int n_embd, int hc, cudaStream_t st) {
    k_hc_mix<<<dim3((n_embd + 255) / 256, T), 256, 0, st>>>(xn, gate, mixed, n_embd, hc);
}
void hc_post_norm(float* res, const float* out, const float* inject, const float* w, float* xn, int T, int n_embd,
                  int hc, float eps, cudaStream_t st) {
    if (hc != 4 || n_embd > 4096) throw std::runtime_error("hc_post_norm: shape");
    k_hc_post_norm<<<T * 4, 512, 0, st>>>(res, out, inject, w, xn, n_embd, eps);
}
void hc_post(float* res, const float* out, const float* inject, int T, int n_embd, int hc, cudaStream_t st) {
    k_hc_post<<<dim3((n_embd + 255) / 256, T), 256, 0, st>>>(res, out, inject, n_embd, hc);
}

void gdn_conv(const float* qkvz, int ld, float* conv_state, const float* w, float* out, int T, int channels, bool commit,
              cudaStream_t st) {
    k_gdn_conv<<<(channels + 255) / 256, 256, 0, st>>>(qkvz, ld, conv_state, w, out, T, channels, commit);
}
void gdn_gates(const float* ba, const float* dt, const float* a, float* beta, float* g, int T, int nvh,
               cudaStream_t st) {
    k_gdn_gates<<<T, 32, 0, st>>>(ba, dt, a, beta, g, nvh);
}
void gdn_delta(const float* qkv, float* state, const float* beta, const float* g, float* out, int T, int nkh, int nvh, bool commit,
               float eps, cudaStream_t st, float* kq) {
    static const int gdn2 = env_int("SOLO_GDN2", 1);
    if (gdn2 && T >= 17) {
        const size_t n = (size_t)T * nkh * SD;
        if (!kq) throw std::runtime_error("gdn_delta: scratch needed from 17 tokens on");
        static const int chk = env_int("SOLO_GDN_CHECK", 0);  // test: against k_gdn_delta (no commit)
        static float* o2 = nullptr;
        const size_t no = (size_t)T * nvh * SD;
        if (chk) {
            static size_t o2n = 0;
            if (no > o2n) {
                if (o2) cudaFree(o2);
                CK(cudaMalloc(&o2, no * 4));
                o2n = no;
            }
            k_gdn_delta<<<dim3(nvh, SD / 32), 32, 0, st>>>(qkv, state, beta, g, o2, T, nkh, nvh, eps, 0);
        }
        k_gdn_qk<<<dim3(T, nkh), 32, 0, st>>>(qkv, kq, kq + n, nkh, nvh, eps);
        k_gdn_delta2<<<dim3(nvh, SD / 8), 32, 0, st>>>(qkv, kq, kq + n, state, beta, g, out, T, nkh, nvh, commit);
        if (chk) {
            std::vector<float> a(no), b(no);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(a.data(), out, no * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), o2, no * 4, cudaMemcpyDeviceToHost));
            double s2 = 0, d2 = 0, mx = 0;
            for (size_t i = 0; i < no; ++i) {
                s2 += (double)b[i] * b[i];
                const double d = (double)a[i] - b[i];
                d2 += d * d;
                mx = std::max(mx, std::fabs(d));
            }
            fprintf(stderr, "gdn check T=%d: rel rms %.3e max %.3e (rms %.3e)\n", T, std::sqrt(d2 / (s2 + 1e-30)), mx, std::sqrt(s2 / no));
        }
        return;
    }
    k_gdn_delta<<<dim3(nvh, SD / 32), 32, 0, st>>>(qkv, state, beta, g, out, T, nkh, nvh, eps, commit);
}
void gdn_out_norm(const float* o, const float* z, int ldz, const float* w, float* out, int T, int nvh, float eps,
                  cudaStream_t st) {
    k_gdn_out_norm<<<T * nvh, SD, 0, st>>>(o, z, ldz, w, out, nvh, eps);
}

void qsa_prep(const float* qf, const float* kin, const float* vin, const float* q_norm, const float* k_norm,
              float* q_out, KVView kv, const int* dpos, int T, int n_head, int n_kv, float eps, float rope_base,
              int n_rot, cudaStream_t st) {
    k_qsa_prep<<<dim3(T, n_head + 2 * n_kv), HD, 0, st>>>(qf, kin, vin, q_norm, k_norm, q_out, kv, dpos, n_head, n_kv,
                                                          eps, rope_base, n_rot);
}

// part must hold T*n_head*nch*(HD+2) floats (64 MB plus one token's 64 chunks). pos0 (host) only sizes the grid;
// nch_force > 0 fixes the chunk count (CUDA graphs: the kernel derives the chunk length from the device position).
void qsa_attend(const float* q, KVView kv, float* out, float* part, int pos0, const int* dpos, int T, int n_head,
                int n_kv, float scale, cudaStream_t st, const int* cells, const int* ncell, int lmax, int nch_force, int t1, int t2, const float* gate_qf) {
    const bool S = kv.ring > 0;
    if (S && !kv.int8) throw std::runtime_error("K/V streaming: int8 cache only");
    if (t2 <= 0) t2 = T;
    int nch;
    if (nch_force > 0) {
        nch = nch_force;
    } else {
        const int L = pos0 + T;
        nch = std::max((L + 255) / 256, std::min(32, (L + AT - 1) / AT));
        const int max_nch = std::max(1, (int)(64 * 1024 * 1024 / ((size_t)T * n_head * (HD + 2) * 4)));
        nch = std::max(1, std::min(nch, std::min(64, max_nch)));
    }
    // SOLO_ATTN_CELLS=n: decode windows split a token's selected cells in chunks of n, so that every chunk has work; 0
    // splits the position range, which leaves most chunks empty in a long context (the earlier behaviour). The fp32 sums
    // group the cells differently. 80: the fastest of 48 - 160
    static const int cells_on = env_int("SOLO_ATTN_CELLS", 80);
    int cell_chunk = 0;
    if (cells_on > 0 && cells && T <= 16 && nch_force <= 0) {
        cell_chunk = cells_on;
        nch = (lmax + cell_chunk - 1) / cell_chunk;
        if (nch > 64) nch = 64, cell_chunk = (lmax + 63) / 64;
    }
    const int G = n_head / n_kv;
    if (G != 8) throw std::runtime_error("attention: 8 query heads per KV head expected");
    static const int tq_on = env_int("SOLO_ATTN_TQ", 1);
    static const int s_on = env_int("SOLO_ATTN_S", 1);
    if ((s_on || S) && cells && T > 16 && kv.int8) {
        // part and out are indexed by the token's place in the chunk
        if (S) k_qsa_attend_s<true><<<dim3(n_kv, nch, t2 - t1), 256, 0, st>>>(q, kv, part, dpos, T, n_head, n_kv, scale, cells, ncell, lmax, t1);
        else k_qsa_attend_s<false><<<dim3(n_kv, nch, t2 - t1), 256, 0, st>>>(q, kv, part, dpos, T, n_head, n_kv, scale, cells, ncell, lmax, t1);
        if (t2 < T) return;  // the last group combines the whole chunk
    }
    else if (tq_on && !cells && T > 16)  // positions below 2,051: in the ring, unwrapped
        k_qsa_attend_tq<<<dim3(n_kv, nch, (T + TQ - 1) / TQ), 256, 0, st>>>(q, kv, part, dpos, T, n_head, n_kv, scale,
                                                                            cells, ncell, lmax);
    else if (S)
        k_qsa_attend<true><<<dim3(n_kv, nch, T), 256, 0, st>>>(q, kv, part, dpos, n_head, n_kv, scale, cells, ncell, lmax, cell_chunk);
    else
        k_qsa_attend<false><<<dim3(n_kv, nch, T), 256, 0, st>>>(q, kv, part, dpos, n_head, n_kv, scale, cells, ncell, lmax, cell_chunk);
    if (gate_qf)
        k_qsa_combine_gate<<<dim3(T, n_head), HD, 0, st>>>(part, out, n_head, nch, kv.int8 ? 1 : 0, gate_qf);
    else
        k_qsa_combine<<<dim3(T, n_head), HD, 0, st>>>(part, out, n_head, nch, kv.int8 ? 1 : 0);
    static const int chk = env_int("SOLO_ATTN_CHECK", 0);  // test: k_qsa_attend_s against k_qsa_attend
    if (chk && s_on && !S && cells && T > 16 && kv.int8) {
        static float* o2 = nullptr;
        static size_t o2n = 0;
        const size_t n = (size_t)T * n_head * HD;
        if (n > o2n) {
            if (o2) cudaFree(o2);
            CK(cudaMalloc(&o2, n * 4));
            o2n = n;
        }
        k_qsa_attend<false><<<dim3(n_kv, nch, T), 256, 0, st>>>(q, kv, part, dpos, n_head, n_kv, scale, cells, ncell, lmax, cell_chunk);
        k_qsa_combine<<<dim3(T, n_head), HD, 0, st>>>(part, o2, n_head, nch, kv.int8 ? 1 : 0);
        std::vector<float> a(n), b(n);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(a.data(), out, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), o2, n * 4, cudaMemcpyDeviceToHost));
        double s2 = 0, d2 = 0, mx = 0;
        for (size_t i = 0; i < n; ++i) {
            s2 += (double)b[i] * b[i];
            const double d = (double)a[i] - b[i];
            d2 += d * d;
            mx = std::max(mx, std::fabs(d));
        }
        fprintf(stderr, "attn check T=%d: rel rms %.3e max %.3e (rms %.3e)\n", T, std::sqrt(d2 / (s2 + 1e-30)), mx, std::sqrt(s2 / n));
    }
}

void gate_sigmoid_mul(float* o, const float* qf, int T, int n_head, int head_dim, cudaStream_t st) {
    k_gate_sigmoid_mul<<<dim3(n_head * head_dim / 256, T), 256, 0, st>>>(o, qf, n_head);
}

void router_topk(const float* logits, int* ids, float* w, int T, int n_expert, int n_used, cudaStream_t st) {
    if (n_expert != 256 || n_used > 8) throw std::runtime_error("router_topk: expects 256 experts, top <= 8");
    k_router_topk<<<T, 256, 0, st>>>(logits, ids, w, n_expert, n_used);
}


// Q40L draft experts: T=1 gate/up, one token, lane-sliced Q4_0 rows.
__device__ __forceinline__ float q40l_dot_ops(const LSRow<T_Q4L>& s, uint32_t sc, const float* xs, const I4Tab& tb) {
    const float d0 = __half2float(*(const __half*)&sc);
    const float d1 = __half2float(*((const __half*)&sc + 1));
    float acc = 0.f;
#pragma unroll
    for (int g8 = 0; g8 < 8; ++g8) {
        float xv[1][8];
#pragma unroll
        for (int k = 0; k < 8; ++k) xv[0][k] = xs[g8 * 8 + k];
        uint32_t w0, w1;
        ls_g8<T_Q4L>(s, g8, tb, w0, w1);
        float sq[1], sx[1];
        qdot8<1>(w0, w1, MAGIC, xv, sq);
        xsum8<1>(xv, sx);
        acc += (g8 < 4 ? d0 : d1) * (sq[0] - 8.f * sx[0]);
    }
    return acc;
}

__device__ __forceinline__ void q40l_load_ops(const uint8_t* p, int lane, LSRow<T_Q4L>& s, uint32_t& sc) {
    const uint4 a = *(const uint4*)(p + lane * 16);
    const uint4 b = *(const uint4*)(p + 512 + lane * 16);
    s.q[0]=a.x; s.q[1]=a.y; s.q[2]=a.z; s.q[3]=a.w;
    s.q[4]=b.x; s.q[5]=b.y; s.q[6]=b.z; s.q[7]=b.w;
    sc = *(const uint32_t*)(p + 1024 + lane * 4);
}

__global__ void __launch_bounds__(128) k_moe_gu_q40l(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                                                    size_t rb, int M, const float* __restrict__ x,
                                                    const int* __restrict__ ids, float* __restrict__ h, int nunits) {
    const int lane = threadIdx.x & 31, gw = blockIdx.x * 4 + (threadIdx.x >> 5), nw = gridDim.x * 4;
    float xs[64];
    const float4* xp = (const float4*)(x + lane * 64);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float4 v = __ldg(xp + i);
        xs[4 * i] = v.x; xs[4 * i + 1] = v.y; xs[4 * i + 2] = v.z; xs[4 * i + 3] = v.w;
    }
    const I4Tab tb = i4_tab();
    for (int u = gw; u < nunits; u += nw) {
        const int ts = u / M, r = u % M, e = ids[ts];
        const uint8_t* pg = Wg + ((size_t)e * M + r) * rb;
        const uint8_t* pu = Wu + ((size_t)e * M + r) * rb;
        LSRow<T_Q4L> sg, su;
        uint32_t scg = 0, scu = 0;
        q40l_load_ops(pg, lane, sg, scg);
        q40l_load_ops(pu, lane, su, scu);
        float gv = q40l_dot_ops(sg, scg, xs, tb);
        float uv = q40l_dot_ops(su, scu, xs, tb);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            gv += __shfl_xor_sync(0xffffffffu, gv, o);
            uv += __shfl_xor_sync(0xffffffffu, uv, o);
        }
        if (lane == 0) h[(size_t)ts * M + r] = silu(gv) * uv;
    }
}

// I4L gate/up decode: expert rows are lane-sliced IQ4_XS (K = 2048). T=1 path shares the
// 64-value token slice in shared memory and computes two rows per warp; T>1 loads x per token.
__device__ __forceinline__ void i4l_dot_quad(const LSRow<T_I4L>& g0, const LSRow<T_I4L>& u0,
                                             const LSRow<T_I4L>& g1, const LSRow<T_I4L>& u1,
                                             const float* shx, int lane, const I4Tab& tb, float& rg0, float& ru0,
                                             float& rg1, float& ru1) {
    const float* xp = shx + lane;
    float ag0[2][2] = {}, au0[2][2] = {}, ag1[2][2] = {}, au1[2][2] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t bg0 = i4_look4(tb, g0.q[j] >> (16 * hh));
            const uint32_t bu0 = i4_look4(tb, u0.q[j] >> (16 * hh));
            const uint32_t bg1 = i4_look4(tb, g1.q[j] >> (16 * hh));
            const uint32_t bu1 = i4_look4(tb, u1.q[j] >> (16 * hh));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float xv = xp[(8 * j + 4 * hh + k) * 32];
                const uint32_t sel = 0x7540u + k;
                const float vg0 = __uint_as_float(SOLO_PRMT(bg0, LS_MAGIC, sel)) - (8388608.0f + 128.0f);
                const float vu0 = __uint_as_float(SOLO_PRMT(bu0, LS_MAGIC, sel)) - (8388608.0f + 128.0f);
                const float vg1 = __uint_as_float(SOLO_PRMT(bg1, LS_MAGIC, sel)) - (8388608.0f + 128.0f);
                const float vu1 = __uint_as_float(SOLO_PRMT(bu1, LS_MAGIC, sel)) - (8388608.0f + 128.0f);
                const int a = j / 4, b = k & 1;
                ag0[a][b] = fmaf(vg0, xv, ag0[a][b]);
                au0[a][b] = fmaf(vu0, xv, au0[a][b]);
                ag1[a][b] = fmaf(vg1, xv, ag1[a][b]);
                au1[a][b] = fmaf(vu1, xv, au1[a][b]);
            }
        }
    }
    auto fin = [&](const LSRow<T_I4L>& r, float a[2][2]) {
        const float d = ls_i4_d(r.x, lane);
        const float da = d * (float)((int)(r.x & 63) - 32);
        const float db = d * (float)((int)((r.x >> 6) & 63) - 32);
        return da * (a[0][0] + a[0][1]) + db * (a[1][0] + a[1][1]);
    };
    rg0 = fin(g0, ag0);
    ru0 = fin(u0, au0);
    rg1 = fin(g1, ag1);
    ru1 = fin(u1, au1);
}

template <int WPB>
__global__ void __launch_bounds__(WPB * 32) k_moe_gu_i4l_token(const uint8_t* __restrict__ Wg,
                                                               const uint8_t* __restrict__ Wu, size_t rb, int M,
                                                               const float* __restrict__ x, const int* __restrict__ ids,
                                                               float* __restrict__ h, int n_used) {
    __shared__ float shx[64 * 32];
    const int lane = threadIdx.x & 31, j = threadIdx.x >> 5, t = blockIdx.y;
    const float* xt = x + (size_t)t * 2048;
    for (int e = (threadIdx.x >> 5); e < 64; e += (blockDim.x >> 5)) shx[e * 32 + lane] = xt[lane * 64 + e];
    __syncthreads();
    const int gw = blockIdx.x * WPB + j, nw = gridDim.x * WPB;
    const int upr = M / 2, nunits = n_used * upr;
    const I4Tab tb = i4_tab();
    for (int u = gw; u < nunits; u += nw) {
        const int ts = t * n_used + u / upr, r0 = (u % upr) * 2, e = ids[ts];
        const size_t ro0 = ((size_t)e * M + r0) * rb, ro1 = ro0 + rb;
        LSRow<T_I4L> g0, u0, g1, u1;
        ls_load<T_I4L>(Wg + ro0, lane, g0);
        ls_load<T_I4L>(Wu + ro0, lane, u0);
        ls_load<T_I4L>(Wg + ro1, lane, g1);
        ls_load<T_I4L>(Wu + ro1, lane, u1);
        float rg0, ru0, rg1, ru1;
        i4l_dot_quad(g0, u0, g1, u1, shx, lane, tb, rg0, ru0, rg1, ru1);
        rg0 = warp_sum(rg0);
        ru0 = warp_sum(ru0);
        rg1 = warp_sum(rg1);
        ru1 = warp_sum(ru1);
        if (lane == 0) {
            h[(size_t)ts * M + r0] = silu(rg0) * ru0;
            h[(size_t)ts * M + r0 + 1] = silu(rg1) * ru1;
        }
    }
}

void moe_gate_up(const DW& g, const DW& u, const float* x, const int* ids, float* h, int T, int n_used,
                 cudaStream_t st) {
    if (g.type == T_I4L) {
        // I4L gate/up (K=2048): one block row of 64-value slices, two output rows per warp;
        // x is shared per token. Arithmetic is the lane-sliced I4L dot (PPL checked at 4.8067).
        if (u.type != T_I4L || g.K != 2048 || g.row_bytes % 4 || (int)g.M % 2 || T <= 0 || n_used <= 0)
            throw std::runtime_error("moe: I4L gate/up expects K=2048, matching gate/up, even M");
        const int M = (int)g.M;
        const int units = n_used * (M / 2);
        const int blocks = std::min(112, (units + 7) / 8);
        k_moe_gu_i4l_token<8><<<dim3(blocks, T), 256, 0, st>>>(g.d, u.d, g.row_bytes, M, x, ids, h, n_used);
        CK(cudaGetLastError());
        return;
    }
    if (g.type == T_Q40L) {
        if (u.type != T_Q40L || T != 1 || n_used != 8 || g.K != 2048 || g.row_bytes != 1152)
            throw std::runtime_error("moe: Q40L gate/up expects T=1, top-8, K=2048");
        const int nunits = (int)g.M * T * n_used;
        const int blocks = std::min(MOE_BLOCKS, (nunits + 3) / 4);
        k_moe_gu_q40l<<<blocks, 128, 0, st>>>(g.d, u.d, g.row_bytes, (int)g.M, x, ids, h, nunits);
        CK(cudaGetLastError());
        return;
    }
    if (g.type == T_I3L8 && g.K == 2048) {  // round 4 default: gate/up packed with 8-slice chunks
        if (u.type != T_I3L8 || n_used != 8) throw std::runtime_error("moe: I3L8 gate/up");
        const int per = (8 * (int)g.M + XE_BPT * XE_NW - 1) / (XE_BPT * XE_NW);
        k_xe_gu<8><<<dim3(XE_BPT, T), XE_NW * 32, 0, st>>>(g.d, u.d, g.row_bytes, (int)g.M, x, ids, h, per);
        CK(cudaGetLastError());
        return;
    }
    switch (g.type) {
        case T_2XXL: return launch_xf_gu<T_2XXL>(g, u, x, ids, h, T, n_used, st);
        case T_2XSL: return launch_xf_gu<T_2XSL>(g, u, x, ids, h, T, n_used, st);
        case T_2SL: return launch_xf_gu<T_2SL>(g, u, x, ids, h, T, n_used, st);
        case T_3XXL: return launch_xf_gu<T_3XXL>(g, u, x, ids, h, T, n_used, st);
        default: break;
    }
    if (g.type == T_I3L) {
        if (u.type != T_I3L || g.K != 2048 || n_used != 8 || g.M % I3_R) throw std::runtime_error("moe: I3L gate/up");
        static const int xe = env_int("SOLO_XE", 1);
        if (xe) {
            const int per = (8 * (int)g.M + XE_BPT * XE_NW - 1) / (XE_BPT * XE_NW);
            k_xe_gu<32><<<dim3(XE_BPT, T), XE_NW * 32, 0, st>>>(g.d, u.d, g.row_bytes, (int)g.M, x, ids, h, per);
            CK(cudaGetLastError());
            return;
        }
        static const int blocks = env_int("SOLO_I3L_BLOCKS", 224);
        const int nunits = T * 8 * (int)g.M / I3_R;
        k_gu_i3l<<<std::min(blocks, (nunits + 3) / 4), 128, 0, st>>>(g.d, u.d, g.row_bytes, (int)g.M, x, ids, h,
                                                                     T * 8);
        CK(cudaGetLastError());
        return;
    }
    SOLO_QTYPE_SWITCH(g.type, launch_gate_up_u, g, u, x, ids, h, T, n_used, st);
}
void moe_down(const DW& d, const float* h, const int* ids, const float* w, float* y, int T, int n_used,
              cudaStream_t st, bool accum) {
    if (accum && d.type != T_Q4_K && d.type != T_IQ4_XS) throw std::runtime_error("moe_down: accumulate only for Q4_K/IQ4_XS");
    switch (d.type) {
        case T_2XXL: return launch_xf_dn<T_2XXL>(d, h, ids, w, y, T, n_used, st);
        case T_2XSL: return launch_xf_dn<T_2XSL>(d, h, ids, w, y, T, n_used, st);
        case T_2SL: return launch_xf_dn<T_2SL>(d, h, ids, w, y, T, n_used, st);
        case T_3XXL: return launch_xf_dn<T_3XXL>(d, h, ids, w, y, T, n_used, st);
        default: break;
    }
    if (d.type == T_I3L8 && d.K == 512) {
        if (d.K != 512 || n_used != 8 || d.M % 4) throw std::runtime_error("moe: I3L8 down");
        static const int xe = env_int("SOLO_XE", 1);
        if (xe) {
            const int per = ((int)d.M + XE_BPT * XE_NW - 1) / (XE_BPT * XE_NW);
            k_xe_dn<<<dim3(XE_BPT, T), XE_NW * 32, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, per);
            CK(cudaGetLastError());
            return;
        }
        static const int blocks = env_int("SOLO_I3L_BLOCKS", 224);
        const int nunits = T * (int)d.M / 4;
        k_dn_i3l<<<std::min(blocks, (nunits + 3) / 4), 128, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, ids, w, y, nunits);
        CK(cudaGetLastError());
        return;
    }
    SOLO_QTYPE_SWITCH(d.type, launch_down, d, h, ids, w, y, T, n_used, st, accum);
}

// IQ3_S expert matrix (nrows rows of K) -> I3L in place, in slabs through a scratch copy; every value of every row
// is compared with the original bit for bit (throws on any difference). Returns T_I3L or T_I3L8.
uint32_t i3l_repack(uint8_t* d, int64_t K, int64_t nrows, cudaStream_t st) {
    if (!(K % 2048 == 0 || K == 512)) throw std::runtime_error("i3l_repack: K");
    // 8-slice chunks for every K by default (SOLO_I3L_L32=1: 32-slice chunks for K = 2048): the half2 prompt GEMM
    // reads rows by k-slice, and 32-slice chunks spread a slice over 6 sectors 128 bytes apart (gate/up GEMM 2.2x
    // slower); 8-slice chunks keep the decode loads coalesced (4 full sectors per warp load)
    static const int l32 = env_int("SOLO_I3L_L32", 0);
    const int l8 = (K == 512 || !l32) ? 1 : 0;
    const uint32_t lt = l8 ? T_I3L8 : T_I3L;
    const size_t rb = (size_t)K / 256 * 110;
    const int64_t slab = std::max<int64_t>(1, (int64_t)LOAD_SLAB / (int64_t)rb);
    uint8_t* tmp;
    unsigned* bad;
    tmp = (uint8_t*)gpu_tmp((size_t)std::min(slab, nrows) * rb);
    bad = (unsigned*)gpu_tmp(4);
    CK(cudaMemsetAsync(bad, 0, 4, st));
    for (int64_t r0 = 0; r0 < nrows; r0 += slab) {
        const int64_t n = std::min(slab, nrows - r0);
        uint8_t* p = d + (size_t)r0 * rb;
        CK(cudaMemcpyAsync(tmp, p, (size_t)n * rb, cudaMemcpyDeviceToDevice, st));
        const long ns = (long)n * (K / 64), n8 = (long)n * (K / 8);
        k_pack_i3l<<<(unsigned)((ns + 255) / 256), 256, 0, st>>>(tmp, p, (int)K, (long)n, l8);
        if (lt == T_I3L) k_check_i3l<T_I3L><<<(unsigned)((n8 + 255) / 256), 256, 0, st>>>(tmp, p, (int)K, (long)n, bad);
        else k_check_i3l<T_I3L8><<<(unsigned)((n8 + 255) / 256), 256, 0, st>>>(tmp, p, (int)K, (long)n, bad);
        CK(cudaGetLastError());
    }
    unsigned hb = 0;
    CK(cudaMemcpyAsync(&hb, bad, 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    gpu_tmp_free(tmp);
    gpu_tmp_free(bad);
    if (hb) throw std::runtime_error(fmt("i3l_repack: %u values differ after re-arrangement", hb));
    return lt;
}
// IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS expert matrix -> D2L in place, as i3l_repack; returns the new type
uint32_t d2l_repack(uint32_t type, uint8_t* d, int64_t K, int64_t nrows, cudaStream_t st) {
    const uint32_t lt = d2l_of(type);
    if (!lt || K % 512) throw std::runtime_error("d2l_repack: type / K");
    const size_t rb = row_bytes(type, K);
    const int64_t slab = std::max<int64_t>(1, (int64_t)LOAD_SLAB / (int64_t)rb);
    uint8_t* tmp;
    unsigned* bad;
    tmp = (uint8_t*)gpu_tmp((size_t)std::min(slab, nrows) * rb);
    bad = (unsigned*)gpu_tmp(4);
    CK(cudaMemsetAsync(bad, 0, 4, st));
    for (int64_t r0 = 0; r0 < nrows; r0 += slab) {
        const int64_t n = std::min(slab, nrows - r0);
        uint8_t* p = d + (size_t)r0 * rb;
        CK(cudaMemcpyAsync(tmp, p, (size_t)n * rb, cudaMemcpyDeviceToDevice, st));
        const unsigned bp = (unsigned)(((long)n * (K / 64) + 255) / 256), bc = (unsigned)(((long)n * (K / 8) + 255) / 256);
#define D2_CASE(T) case T: k_pack_d2l<T><<<bp, 256, 0, st>>>(tmp, p, (int)K, (long)n); \
                           k_check_d2l<T><<<bc, 256, 0, st>>>(tmp, p, (int)K, (long)n, bad); break
        switch (lt) { D2_CASE(T_2XXL); D2_CASE(T_2XSL); D2_CASE(T_2SL); D2_CASE(T_3XXL); }
#undef D2_CASE
        CK(cudaGetLastError());
    }
    unsigned hb = 0;
    CK(cudaMemcpyAsync(&hb, bad, 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    gpu_tmp_free(tmp);
    gpu_tmp_free(bad);
    if (hb) throw std::runtime_error(fmt("d2l_repack: %u values differ after re-arrangement", hb));
    return lt;
}
void silu_mul(const float* g, const float* u, float* h, int n, cudaStream_t st) {
    k_silu_mul<<<(n + 255) / 256, 256, 0, st>>>(g, u, h, n);
}
void ffn_combine(float* moe, const float* sh, const float* sg, int T, int n_embd, cudaStream_t st) {
    k_ffn_combine<<<dim3((n_embd + 255) / 256, T), 256, 0, st>>>(moe, sh, sg, n_embd);
}

void ple_apply(float* res, const float* key, const float* value, const float* nk, const float* nq, const float* nc,
               const float* conv_w, float* hist, float* scratch, int T, int n_embd, int hc, int kern, int dil,
               float eps, cudaStream_t st, bool commit) {
    if (kern != 4 || dil != 3) throw std::runtime_error("ple: kernel 4, dilation 3 expected");
    float* A = scratch;
    float* B = scratch + (size_t)T * hc * n_embd;
    k_ple_gate<<<T * hc, 256, 0, st>>>(res, key, value, nk, nq, nc, A, B, n_embd, hc, eps);
    const int C = hc * n_embd;
    k_ple_conv<4, 3><<<(C + 255) / 256, 256, 0, st>>>(res, A, B, conv_w, hist, T, C, commit);
}

// advance the PLE conv history by the first n saved conv inputs B (deferred commit)
void ple_commit(const float* B, const float* conv_w, float* hist, int n, int C, cudaStream_t st) {
    k_ple_conv<4, 3><<<(C + 255) / 256, 256, 0, st>>>(nullptr, nullptr, B, conv_w, hist, n, C, 1);
}

void bf16_rows_to_f32(const uint16_t* src, float* dst, int n, cudaStream_t st) {
    k_bf16_f32<<<(n + 255) / 256, 256, 0, st>>>(src, dst, n);
}

void q8_round(float* x, int K, int T, cudaStream_t st) {
    k_q8_round<<<dim3((unsigned)(K / 32), (unsigned)T), 32, 0, st>>>(x, K);
}

__global__ void k_mul(float* __restrict__ x, int n, float s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

void vec_mul(float* x, int n, float s, cudaStream_t st) {
    k_mul<<<(n + 255) / 256, 256, 0, st>>>(x, n, s);
}

}  // namespace solo

namespace solo {
namespace {
// MTP input (graph_mtp): per stream s, [rms(e) * enorm | rms(h over all streams) * hnorm, stream s]
__global__ void k_mtp_prep(const float* __restrict__ x0, const float* __restrict__ hin, const float* __restrict__ enorm,
                           const float* __restrict__ hnorm, float* __restrict__ eh, int n_embd, int hc, float eps) {
    const int t = blockIdx.x;
    const float* e = x0 + (size_t)t * n_embd;
    const float* h = hin + (size_t)t * hc * n_embd;
    float se = 0.f, sh = 0.f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) se += e[i] * e[i];
    for (int i = threadIdx.x; i < hc * n_embd; i += blockDim.x) sh += h[i] * h[i];
    se = block_sum(se);
    sh = block_sum(sh);
    const float re = rsqrtf(se / n_embd + eps), rh = rsqrtf(sh / (hc * n_embd) + eps);
    for (int s = 0; s < hc; ++s) {
        float* o = eh + ((size_t)t * hc + s) * 2 * n_embd;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            o[i] = (e[i] * re) * enorm[i];
            o[n_embd + i] = (h[s * n_embd + i] * rh) * hnorm[s * n_embd + i];
        }
    }
}
}  // namespace

void mtp_prep(const float* x0, const float* hin, const float* enorm, const float* hnorm, float* eh, int T, int n_embd,
              int hc, float eps, cudaStream_t st) {
    k_mtp_prep<<<T, 256, 0, st>>>(x0, hin, enorm, hnorm, eh, n_embd, hc, eps);
}
}  // namespace solo

namespace solo {
void moe_gate_up_g(const DW& g, const DW& u, const float* x, const int* pairs, const int* toks, const GTile* tiles,
                   const int* ntiles, int max_tiles, float* eg, float* eu, cudaStream_t st) {
    SOLO_QTYPE_SWITCH(g.type, launch_gate_up_g, g, u, x, pairs, toks, tiles, ntiles, max_tiles, eg, eu, st);
}
void moe_down_g(const DW& d, const float* h, const int* pairs, const GTile* tiles, const int* ntiles, int max_tiles,
                float* yp, cudaStream_t st) {
    SOLO_QTYPE_SWITCH(d.type, launch_down_g, d, h, pairs, tiles, ntiles, max_tiles, yp, st);
}
}  // namespace solo

namespace solo {
// router logits + shared expert gate/up in one launch (decode/windows), the shared down projection later
bool shared_router_fusable(const DW& g, const DW& u, const DW& d, const DW& router) {
    static const int on = env_int("SOLO_ROUTER_FUSE", 1) && env_int("SOLO_Q8L_MV", 1);
    return on && g.type == T_Q8L && u.type == T_Q8L && d.type == T_Q8L && g.K == 2048 && d.K == 512 && d.M % 4 == 0 &&
           router.type == T_F32 && router.K == 2048 && router.E == 1;
}
void shared_gu_router(const DW& g, const DW& u, const float* wsg, const DW& router, const float* x, float* h, float* sg,
                      float* rlog, int T, cudaStream_t st) {
    const int NR = (int)router.M;
    k_q8l_shared_gu<4><<<dim3((unsigned)((g.M + 1 + NR + 3) / 4), (unsigned)T), 128, 0, st>>>(
        g.d, u.d, g.row_bytes, (int)g.M, wsg, x, h, sg, (const float*)router.d, rlog, NR);
}
void shared_down_q8l(const DW& d, const float* h, const float* sg, float* moe, int T, cudaStream_t st) {
    static const int r = env_int("SOLO_SHD_R", 2);
    if (r == 1)
        k_q8l_shared_down<1, 1><<<dim3((unsigned)((d.M + 3) / 4), (unsigned)T), 128, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, sg, moe);
    else if (r == 2)
        k_q8l_shared_down<1, 2><<<dim3((unsigned)((d.M + 7) / 8), (unsigned)T), 128, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, sg, moe);
    else
        k_q8l_shared_down<1, 4><<<dim3((unsigned)((d.M + 15) / 16), (unsigned)T), 128, 0, st>>>(d.d, d.row_bytes, (int)d.M, h, sg, moe);
}

void router_topk_shared_down(const float* logits, int* ids, float* w, const DW& d, const float* h, const float* sg,
                             float* moe, int T, int n_expert, int n_used, cudaStream_t st) {
    if (d.type != T_Q8L || d.K != 512) throw std::runtime_error("router_topk_shared_down: Q8L K=512 expected");
    const int nb = ((int)d.M + 15) / 16;
    k_router_topk_shared_down<<<dim3((unsigned)(nb + 1), (unsigned)T), 256, 0, st>>>(
        logits, ids, w, d.d, d.row_bytes, (int)d.M, h, sg, moe, n_expert, n_used, nb);
}


void shared_ffn(const DW& g, const DW& u, const DW& d, const float* wsg, const float* x, float* h, float* sg,
                float* moe, int T, cudaStream_t st) {
    SOLO_QTYPE_SWITCH(g.type, launch_shared, g, u, d, wsg, x, h, sg, moe, T, st);
}
}  // namespace solo

namespace solo {
void hc_up_mix(const DW& up, const float* part, int P, int nr, bool has_inject, const float* xn, float* mixed, float* inject,
               int T, int n_embd, cudaStream_t st) {
    SOLO_TYPE_SWITCH(up.type, launch_hc_up_mix, up, part, P, nr, has_inject, xn, mixed, inject, T, n_embd, st);
}
}  // namespace solo

namespace solo {
void gdn_fused(const float* qkv, const float* x, const uint16_t* wba, const float* dt, const float* a, float* state,
               const float* z, int ldz, const float* nw, float* out, int T, int nkh, int nvh, int K, float eps,
               bool commit, float* beta_out, float* g_out, cudaStream_t st, uint32_t wba_type, int wba_rb) {
    static const int g4 = env_int("SOLO_GDN4", 1);
    if (wba_type == T_Q8_0)
        k_gdn_fused4<T_Q8_0><<<nvh, 512, 0, st>>>(qkv, x, wba, wba_rb, dt, a, state, z, ldz, nw, out, T, nkh, nvh, K, eps,
                                                  commit ? 1 : 0, beta_out, g_out);
    else if (g4)
        k_gdn_fused4<T_BF16><<<nvh, 512, 0, st>>>(qkv, x, wba, 0, dt, a, state, z, ldz, nw, out, T, nkh, nvh, K, eps,
                                                  commit ? 1 : 0, beta_out, g_out);
    else
        k_gdn_fused<<<nvh, SD, 0, st>>>(qkv, x, wba, dt, a, state, z, ldz, nw, out, T, nkh, nvh, K, eps, commit ? 1 : 0,
                                        beta_out, g_out);
}
}  // namespace solo

namespace solo {
// hc tail scratch of the model this thread serves (scratch.h)
#define g_hct_part (scratch().hct_part)
#define g_hct_bar (scratch().hct_bar)
#define g_hct_nsm (scratch().hct_nsm)
size_t hc_tail_vram() { return gpu_round(((size_t)hct::P * 8 * 260 + 4) * 4) + gpu_round(8); }
void hc_tail_init() {
    if (g_hct_part) return;
    g_hct_part = (float*)gpu_alloc(((size_t)hct::P * 8 * 260 + 4) * 4, "hc scratch");
    g_hct_bar = (unsigned long long*)gpu_alloc(8, "hc scratch");
    CK(cudaMemset(g_hct_bar, 0, 8));
    // the SM count of this model's card, not of card 0
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&g_hct_nsm, cudaDevAttrMultiProcessorCount, dev));
}
bool hc_tail(const DW& di, const DW& up, float* res, const float* out, const float* inject_in, const float* nw,
             float* xn, float* mixed, float* inject_out, int mode, int T, int n_embd, float eps, cudaStream_t st,
             const uint8_t* up_q6h) {
    if (T < 1 || T > 8 || n_embd != hct::E || di.type != T_Q8L ||
        (up.type != T_Q8L && up.type != T_Q6_K) || di.K != hct::KDI ||
        (di.M != 256 && di.M != 260) || up.K != 256 || up.M != 4 * n_embd)
        return false;
    if (!g_hct_part) hc_tail_init();
    Scratch& S = scratch();  // one thread-local lookup per call, not per use
    if (up.type == T_Q8L)
        hc_tail_launch<T_Q8L>(di.d, di.row_bytes, up.d, up.row_bytes, res, out, inject_in, nw, xn, S.hct_part, mixed,
                              inject_out, mode, (int)di.M, eps, S.hct_bar, T, S.hct_nsm, st);
    else if (up_q6h) {
        if (T == 1 && mode != 0 && di.M == 260 && S.hct_nsm == 56)
            hct_t1::k_hc_tail_t1<<<S.hct_nsm, hct::NTHR, 0, st>>>(
                di.d, di.row_bytes, up_q6h, HC_Q6H_PAIR_BYTES, res, out, inject_in, nw, xn, S.hct_part, mixed,
                inject_out, mode, (int)di.M, eps, S.hct_part + (size_t)hct::P * 8 * 260, S.hct_bar);
        else
            hc_tail_launch<hct::T_Q6H>(di.d, di.row_bytes, up_q6h, HC_Q6H_PAIR_BYTES, res, out, inject_in, nw, xn,
                                       S.hct_part, mixed, inject_out, mode, (int)di.M, eps, S.hct_bar, T, S.hct_nsm, st);
    } else
        hc_tail_launch<T_Q6_K>(di.d, di.row_bytes, up.d, up.row_bytes, res, out, inject_in, nw, xn, S.hct_part, mixed,
                               inject_out, mode, (int)di.M, eps, S.hct_bar, T, S.hct_nsm, st);
    CK(cudaGetLastError());
    return true;
}
}  // namespace solo
