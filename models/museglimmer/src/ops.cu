// Project Muse: Muse-specific ops (own CUDA implementation).
#include "ops.h"
#include "muse_q4k.cuh"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace muse {

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void __launch_bounds__(256) k_emb_q4k(const uint8_t * emb, int64_t ne0, int n, const int * ids, float * out) {
    const int t = blockIdx.x;
    if (t >= n) return;
    const int id = ids[t];
    const size_t row_bytes = (size_t) (ne0 / 256) * sizeof(block_q4_K);
    const uint8_t * row = emb + (size_t) id * row_bytes;
    float * y = out + (size_t) t * ne0;
    for (int64_t c = threadIdx.x; c < ne0; c += blockDim.x) {
        y[c] = q4k_value(row, (int) c);
    }
}

__global__ void __launch_bounds__(256) k_rms_norm(const float * x, const float * w, int rows, int cols,
                                                   float eps, float * y) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float * xr = x + (size_t) row * cols;
    float * yr = y + (size_t) row * cols;

    float ss = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = xr[c];
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float red[32];
    __shared__ float scale;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) scale = rsqrtf(t / (float) cols + eps);
    }
    __syncthreads();
    const float sc = scale;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = xr[c] * sc;
        if (w) v *= w[c];
        yr[c] = v;
    }
}

__global__ void __launch_bounds__(128) k_rms_norm_heads(const float * x, const float * w, int rows, int heads,
                                                        int head_dim, float eps, float * y) {
    const int idx = blockIdx.x;
    const int row = idx / heads;
    const int head = idx - row * heads;
    if (row >= rows) return;
    const float * xh = x + ((size_t) row * heads + head) * head_dim;
    float * yh = y + ((size_t) row * heads + head) * head_dim;

    float ss = 0.f;
    for (int c = threadIdx.x; c < head_dim; c += blockDim.x) {
        const float v = xh[c];
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float red[32];
    __shared__ float scale;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) scale = rsqrtf(t / (float) head_dim + eps);
    }
    __syncthreads();
    const float sc = scale;
    for (int c = threadIdx.x; c < head_dim; c += blockDim.x) {
        float v = xh[c] * sc;
        if (w) v *= w[c];
        yh[c] = v;
    }
}

__global__ void __launch_bounds__(64) k_rope_norm(float * x, int rows, int heads, int head_dim, int n_rot,
                                                   int start_pos, float freq_base) {
    const int idx = blockIdx.x;
    const int row = idx / heads;
    const int head = idx - row * heads;
    if (row >= rows) return;
    const int j = threadIdx.x;
    if (2 * j + 1 >= n_rot) return;
    const int pos = start_pos + row;
    const float theta_scale = powf(freq_base, -2.0f / (float) n_rot);
    const float theta = (float) pos * powf(theta_scale, (float) j);
    const float c = cosf(theta), s = sinf(theta);
    float * p = x + ((size_t) row * heads + head) * head_dim;
    const float x0 = p[2 * j];
    const float x1 = p[2 * j + 1];
    p[2 * j]     = x0 * c - x1 * s;
    p[2 * j + 1] = x0 * s + x1 * c;
}

__global__ void __launch_bounds__(64) k_rope_neox(float * x, int rows, int heads, int head_dim, int n_rot,
                                                  int start_pos, float freq_base) {
    const int idx = blockIdx.x;
    const int row = idx / heads;
    const int head = idx - row * heads;
    if (row >= rows) return;
    const int j = threadIdx.x;
    const int half = n_rot / 2;
    if (j >= half) return;
    const int pos = start_pos + row;
    const float theta_scale = powf(freq_base, -2.0f / (float) n_rot);
    const float theta = (float) pos * powf(theta_scale, (float) j);
    const float c = cosf(theta), s = sinf(theta);
    float * p = x + ((size_t) row * heads + head) * head_dim;
    const float x0 = p[j];
    const float x1 = p[j + half];
    p[j]        = x0 * c - x1 * s;
    p[j + half] = x0 * s + x1 * c;
}

template <int N>
__global__ void __launch_bounds__(N / 2) k_fwht(float * x, int nsegs) {
    const int seg = blockIdx.x;
    if (seg >= nsegs) return;
    float * base = x + (size_t) seg * N;
    __shared__ float s[N];
    for (int i = threadIdx.x; i < N; i += blockDim.x) s[i] = base[i];
    __syncthreads();
#pragma unroll
    for (int len = 1; len < N; len <<= 1) {
        for (int t = threadIdx.x; t < N / 2; t += blockDim.x) {
            const int grp = t / len;
            const int j = t % len;
            const int idx = grp * 2 * len + j;
            const float u = s[idx], v = s[idx + len];
            s[idx] = u + v;
            s[idx + len] = u - v;
        }
        __syncthreads();
    }
    const float inv = rsqrtf((float) N);
    for (int i = threadIdx.x; i < N; i += blockDim.x) base[i] = s[i] * inv;
}

__global__ void k_swiglu(const float * gate, const float * up, int64_t n, float * out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = gate[i];
    out[i] = (x / (1.f + expf(-x))) * up[i];
}

__global__ void k_swiglu_split(const float * gu, int rows, int cols, float * out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n = (int64_t) rows * cols;
    if (i >= n) return;
    const int r = (int) (i / cols);
    const int c = (int) (i - (int64_t) r * cols);
    const float x = gu[(size_t) r * 2 * cols + c];
    out[i] = (x / (1.f + expf(-x))) * gu[(size_t) r * 2 * cols + cols + c];
}

__global__ void k_sigmoid_gate(const float * x, const float * gate, int64_t n, float * out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = x[i] / (1.f + expf(-gate[i]));
}

__global__ void k_logits_scale_softcap(float * x, int64_t n, float scale, float cap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (cap > 0.f) {
        x[i] = cap * tanhf(x[i] * scale / cap);
    } else {
        x[i] *= scale;
    }
}

__global__ void k_add(const float * a, const float * b, int64_t n, float * out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] + b[i];
}

__global__ void __launch_bounds__(256) k_split_qkvg(const float * __restrict__ src, int rows,
                                                    int q_dim, int kv_dim, float * __restrict__ q,
                                                    float * __restrict__ k, float * __restrict__ v,
                                                    float * __restrict__ gate) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int nq4 = q_dim / 4;
    const int nkv4 = kv_dim / 4;
    const int total = 2 * nq4 + 2 * nkv4;
    const float4 * s = (const float4 *) (src + (size_t) row * (2 * q_dim + 2 * kv_dim));
    float4 * q4 = (float4 *) (q + (size_t) row * q_dim);
    float4 * k4 = (float4 *) (k + (size_t) row * kv_dim);
    float4 * v4 = (float4 *) (v + (size_t) row * kv_dim);
    float4 * g4 = (float4 *) (gate + (size_t) row * q_dim);
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        const float4 x = s[i];
        if (i < nq4) q4[i] = x;
        else if (i < nq4 + nkv4) k4[i - nq4] = x;
        else if (i < nq4 + 2 * nkv4) v4[i - nq4 - nkv4] = x;
        else g4[i - nq4 - 2 * nkv4] = x;
    }
}

__global__ void __launch_bounds__(256) k_split_qkv(const float * __restrict__ src, int rows,
                                                   int q_dim, int kv_dim, float * __restrict__ q,
                                                   float * __restrict__ k, float * __restrict__ v) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int nq4 = q_dim / 4;
    const int nkv4 = kv_dim / 4;
    const int total = nq4 + 2 * nkv4;
    const float4 * s = (const float4 *) (src + (size_t) row * (q_dim + 2 * kv_dim));
    float4 * q4 = (float4 *) (q + (size_t) row * q_dim);
    float4 * k4 = (float4 *) (k + (size_t) row * kv_dim);
    float4 * v4 = (float4 *) (v + (size_t) row * kv_dim);
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        const float4 x = s[i];
        if (i < nq4) q4[i] = x;
        else if (i < nq4 + nkv4) k4[i - nq4] = x;
        else v4[i - nq4 - nkv4] = x;
    }
}

__global__ void __launch_bounds__(256) k_nll_targets(const float * logits, const int * targets,
                                                     int rows, int n_vocab, float * out) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float * lp = logits + (size_t) row * n_vocab;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    __shared__ float red[32];
    __shared__ float bmax, bsum;

    float mx = -INFINITY;
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) mx = fmaxf(mx, lp[i]);
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[wid] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -INFINITY;
#pragma unroll
        for (int o = 16; o; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (threadIdx.x == 0) bmax = t;
    }
    __syncthreads();

    float sum = 0.f;
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) sum += expf(lp[i] - bmax);
    sum = warp_sum(sum);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
#pragma unroll
        for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) bsum = t;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int target = targets[row];
        out[row] = (target >= 0 && target < n_vocab) ? (bmax + logf(bsum) - lp[target]) : 0.f;
    }
}

__device__ __forceinline__ bool better_pair(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

__global__ void __launch_bounds__(256) k_argmax_rows(const float * logits, int rows, int n_vocab, int * out) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float * lp = logits + (size_t) row * n_vocab;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) {
        const float v = lp[i];
        if (better_pair(v, i, bv, bi)) { bv = v; bi = i; }
    }
#pragma unroll
    for (int off = 16; off; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fv = -INFINITY;
        int fi = 0x7fffffff;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) {
            if (better_pair(sv[w], si[w], fv, fi)) { fv = sv[w]; fi = si[w]; }
        }
        out[row] = fi;
    }
}

__global__ void __launch_bounds__(256) k_argmax_rows_pair(const float * logits, int rows, int n_vocab,
                                                          int * out_ids, float * out_vals) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float * lp = logits + (size_t) row * n_vocab;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) {
        const float v = lp[i];
        if (better_pair(v, i, bv, bi)) { bv = v; bi = i; }
    }
#pragma unroll
    for (int off = 16; off; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fv = -INFINITY;
        int fi = 0x7fffffff;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) {
            if (better_pair(sv[w], si[w], fv, fi)) { fv = sv[w]; fi = si[w]; }
        }
        out_ids[row] = fi;
        out_vals[row] = fv;
    }
}

__global__ void __launch_bounds__(256) k_topk_rows(const float * logits, int rows, int n_vocab, int k,
                                                   int * ids, float * vals) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const float * lp = logits + (size_t) row * n_vocab;
    float lv[16];
    int li[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) { lv[t] = -INFINITY; li[t] = 0x7fffffff; }
    float worst = -INFINITY;
    int worst_id = 0x7fffffff;
    for (int i = tid; i < n_vocab; i += nth) {
        const float v = lp[i];
        if (v > worst || (v == worst && i < worst_id)) {
            int pos = 15;
            while (pos > 0 && (v > lv[pos - 1] || (v == lv[pos - 1] && i < li[pos - 1]))) {
                lv[pos] = lv[pos - 1];
                li[pos] = li[pos - 1];
                --pos;
            }
            lv[pos] = v;
            li[pos] = i;
            worst = lv[15];
            worst_id = li[15];
        }
    }
    __shared__ float shv[256 * 16];
    __shared__ int shi[256 * 16];
    __shared__ int head[256];
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        shv[tid * 16 + t] = lv[t];
        shi[tid * 16 + t] = li[t];
    }
    head[tid] = 0;
    __syncthreads();
    if (tid == 0) {
        for (int t = 0; t < k; ++t) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            int bw = 0;
            for (int w = 0; w < nth; ++w) {
                const int h = head[w];
                if (h >= 16) continue;
                const float v = shv[w * 16 + h];
                const int id = shi[w * 16 + h];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; bw = w; }
            }
            ids[(size_t) row * k + t] = bi;
            vals[(size_t) row * k + t] = bv;
            ++head[bw];
        }
    }
}

} // namespace

void argmax_rows_f32(const float * logits, int rows, int n_vocab, int * out_ids) {
    if (rows <= 0 || n_vocab <= 0) return;
    k_argmax_rows<<<rows, 256>>>(logits, rows, n_vocab, out_ids);
    ck(cudaGetLastError(), "k_argmax_rows");
}

void argmax_rows_pair_f32(const float * logits, int rows, int n_vocab, int * out_ids, float * out_vals) {
    if (rows <= 0 || n_vocab <= 0) return;
    k_argmax_rows_pair<<<rows, 256>>>(logits, rows, n_vocab, out_ids, out_vals);
    ck(cudaGetLastError(), "k_argmax_rows_pair");
}

void topk_rows_f32(float * logits, int rows, int n_vocab, int k, int * out_ids, float * out_vals) {
    if (rows <= 0 || n_vocab <= 0 || k <= 0) return;
    if (k > 16) throw std::runtime_error("topk_rows_f32: k > 16 unsupported");
    k_topk_rows<<<rows, 256>>>(logits, rows, n_vocab, k, out_ids, out_vals);
    ck(cudaGetLastError(), "k_topk_rows");
}

void embedding_q4k_rows(const uint8_t * emb, int64_t ne0, int n_tokens, const int * ids, float * out) {
    if (n_tokens <= 0) return;
    if (ne0 <= 0 || ne0 % 256 != 0) throw std::runtime_error("embedding: ne0 must be a multiple of 256");
    k_emb_q4k<<<n_tokens, 256>>>(emb, ne0, n_tokens, ids, out);
    ck(cudaGetLastError(), "k_emb_q4k");
}

void rms_norm_f32(const float * x, const float * w, int rows, int cols, float eps, float * y) {
    if (rows <= 0) return;
    k_rms_norm<<<rows, 256>>>(x, w, rows, cols, eps, y);
    ck(cudaGetLastError(), "k_rms_norm");
}

void rms_norm_heads_f32(const float * x, const float * w, int rows, int heads, int head_dim, float eps, float * y) {
    if (rows <= 0) return;
    k_rms_norm_heads<<<rows * heads, 128>>>(x, w, rows, heads, head_dim, eps, y);
    ck(cudaGetLastError(), "k_rms_norm_heads");
}

void rope_norm_f32(float * x, int rows, int heads, int head_dim, int n_rot, int start_pos, float freq_base) {
    if (rows <= 0 || n_rot <= 0) return;
    if (n_rot > head_dim || n_rot > 128) throw std::runtime_error("rope_norm_f32: bad n_rot");
    const int threads = n_rot / 2 > 0 ? n_rot / 2 : 1;
    k_rope_norm<<<rows * heads, threads>>>(x, rows, heads, head_dim, n_rot, start_pos, freq_base);
    ck(cudaGetLastError(), "k_rope_norm");
}

void rope_neox_f32(float * x, int rows, int heads, int head_dim, int n_rot, int start_pos, float freq_base) {
    if (rows <= 0 || n_rot <= 0) return;
    if (n_rot > head_dim || n_rot > 128 || (n_rot & 1)) throw std::runtime_error("rope_neox_f32: bad n_rot");
    const int threads = n_rot / 2 > 0 ? n_rot / 2 : 1;
    k_rope_neox<<<rows * heads, threads>>>(x, rows, heads, head_dim, n_rot, start_pos, freq_base);
    ck(cudaGetLastError(), "k_rope_neox");
}

void fwht_rotate_f32(float * x, int rows, int heads, int head_dim, int n_rot) {
    if (rows <= 0) return;
    if (head_dim % n_rot != 0) throw std::runtime_error("fwht_rotate_f32: head_dim must be a multiple of n_rot");
    const int nsegs = rows * heads * (head_dim / n_rot);
    if (n_rot == 128) {
        k_fwht<128><<<nsegs, 64>>>(x, nsegs);
    } else if (n_rot == 64) {
        k_fwht<64><<<nsegs, 32>>>(x, nsegs);
    } else {
        throw std::runtime_error("fwht_rotate_f32: n_rot must be 64 or 128");
    }
    ck(cudaGetLastError(), "k_fwht");
}

void swiglu_f32(const float * gate, const float * up, int64_t n, float * out) {
    if (n <= 0) return;
    const int64_t blocks = (n + 255) / 256;
    k_swiglu<<<(unsigned) blocks, 256>>>(gate, up, n, out);
    ck(cudaGetLastError(), "k_swiglu");
}

void swiglu_split_f32(const float * gu, int rows, int cols, float * out) {
    if (rows <= 0 || cols <= 0) return;
    const int64_t n = (int64_t) rows * cols;
    const int64_t blocks = (n + 255) / 256;
    k_swiglu_split<<<(unsigned) blocks, 256>>>(gu, rows, cols, out);
    ck(cudaGetLastError(), "k_swiglu_split");
}

void sigmoid_gate_f32(const float * x, const float * gate, int64_t n, float * out) {
    if (n <= 0) return;
    const int64_t blocks = (n + 255) / 256;
    k_sigmoid_gate<<<(unsigned) blocks, 256>>>(x, gate, n, out);
    ck(cudaGetLastError(), "k_sigmoid_gate");
}

void logits_scale_softcap_f32(float * x, int64_t n, float scale, float cap) {
    if (n <= 0) return;
    const int64_t blocks = (n + 255) / 256;
    k_logits_scale_softcap<<<(unsigned) blocks, 256>>>(x, n, scale, cap);
    ck(cudaGetLastError(), "k_logits_scale_softcap");
}

void add_f32(const float * a, const float * b, int64_t n, float * out) {
    if (n <= 0) return;
    const int64_t blocks = (n + 255) / 256;
    k_add<<<(unsigned) blocks, 256>>>(a, b, n, out);
    ck(cudaGetLastError(), "k_add");
}

void split_qkvg_f32(const float * src, int rows, int q_dim, int kv_dim,
                    float * q, float * k, float * v, float * gate) {
    if (rows <= 0) return;
    if (q_dim <= 0 || kv_dim <= 0 || q_dim % 4 != 0 || kv_dim % 4 != 0) {
        throw std::runtime_error("split_qkvg_f32: dims must be multiples of 4");
    }
    k_split_qkvg<<<rows, 256>>>(src, rows, q_dim, kv_dim, q, k, v, gate);
    ck(cudaGetLastError(), "k_split_qkvg");
}

void split_qkv_f32(const float * src, int rows, int q_dim, int kv_dim,
                   float * q, float * k, float * v) {
    if (rows <= 0) return;
    if (q_dim <= 0 || kv_dim <= 0 || q_dim % 4 != 0 || kv_dim % 4 != 0) {
        throw std::runtime_error("split_qkv_f32: dims must be multiples of 4");
    }
    k_split_qkv<<<rows, 256>>>(src, rows, q_dim, kv_dim, q, k, v);
    ck(cudaGetLastError(), "k_split_qkv");
}

void nll_targets_f32(const float * logits, const int * targets, int rows, int n_vocab, float * nll) {
    if (rows <= 0) return;
    k_nll_targets<<<rows, 256>>>(logits, targets, rows, n_vocab, nll);
    ck(cudaGetLastError(), "k_nll_targets");
}

} // namespace muse
