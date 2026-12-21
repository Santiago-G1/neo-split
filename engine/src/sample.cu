// Project Neo: sampling on the GPU, one block per logits row, so only token ids leave the card.
// Filters as llama.cpp's samplers define them (top-k, top-p over the probabilities after temperature, min-p
// relative to the top probability); the draw is a Gumbel-max over the kept tokens, an exact sample of the
// renormalized distribution. temp <= 0: argmax. Also reports the top probability (softmax at temperature 1),
// which gates MTP drafts.
#include "sample.h"
#include "util.h"

#include <cfloat>

namespace solo {

namespace {

constexpr int NT = 1024;

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ float bred(float v, bool is_max) {
    __shared__ float sh[32];
    __shared__ float res;
    v = is_max ? wmax(v) : wsum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float x = sh[threadIdx.x];
        x = is_max ? wmax(x) : wsum(x);
        if (threadIdx.x == 0) res = x;
    }
    __syncthreads();
    return res;
}
__device__ int bred_count(int v) {
    __shared__ int shc[32];
    __shared__ int rc;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) shc[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        int x = shc[threadIdx.x];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        if (threadIdx.x == 0) rc = x;
    }
    __syncthreads();
    return rc;
}

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}

// fp64 argmax with (value, lowest index) ties (the Gumbel draw)
__device__ void bargmax_d(double v, int i, double* bv, int* bi) {
    __shared__ double sv[32];
    __shared__ int si[32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const double ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (ov > v || (ov == v && oi < i)) {
            v = ov;
            i = oi;
        }
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        sv[threadIdx.x >> 5] = v;
        si[threadIdx.x >> 5] = i;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        v = sv[threadIdx.x];
        i = si[threadIdx.x];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const double ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, i, o);
            if (ov > v || (ov == v && oi < i)) {
                v = ov;
                i = oi;
            }
        }
        if (threadIdx.x == 0) {
            *bv = v;
            *bi = i;
        }
    }
    __syncthreads();
}

// argmax with (value, lowest index) ties
__device__ void bargmax(float v, int i, float* bv, int* bi) {
    __shared__ float sv[32];
    __shared__ int si[32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (ov > v || (ov == v && oi < i)) {
            v = ov;
            i = oi;
        }
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        sv[threadIdx.x >> 5] = v;
        si[threadIdx.x >> 5] = i;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        v = sv[threadIdx.x];
        i = si[threadIdx.x];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, i, o);
            if (ov > v || (ov == v && oi < i)) {
                v = ov;
                i = oi;
            }
        }
        if (threadIdx.x == 0) {
            *bv = v;
            *bi = i;
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(NT) k_sample(const float* __restrict__ logits, int V, SampleParams sp, uint64_t seed,
                                               int* __restrict__ out_tok, float* __restrict__ out_p) {
    const int r = blockIdx.x;
    const float* l = logits + (size_t)r * V;
    __shared__ float s_bv;
    __shared__ double s_bvd;
    __shared__ int s_bi;
    // max and argmax
    float mv = -FLT_MAX;
    int mi = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += NT)
        if (l[i] > mv) {
            mv = l[i];
            mi = i;
        }
    bargmax(mv, mi, &s_bv, &s_bi);
    const float lmax = s_bv;
    const int amax = s_bi;
    // top probability at temperature 1 (only when the caller requested it)
    if (out_p) {
        float se = 0.f;
        for (int i = threadIdx.x; i < V; i += NT) se += expf(l[i] - lmax);
        se = bred(se, false);
        if (threadIdx.x == 0) out_p[r] = 1.0f / se;
    }
    if (sp.temp <= 0.f) {
        if (threadIdx.x == 0) out_tok[r] = amax;
        return;
    }
    const float it = 1.0f / sp.temp;
    // threshold on the logit: keep l >= thr
    float thr = -FLT_MAX;
    if (sp.top_k > 0 && sp.top_k < V) {
        // the k-th largest logit by bisection over the value range
        float lo = -FLT_MAX, hi = lmax;
        float mn = FLT_MAX;
        for (int i = threadIdx.x; i < V; i += NT) mn = fminf(mn, l[i]);
        lo = -bred(-mn, true);
        for (int itn = 0; itn < 40; ++itn) {
            const float mid = 0.5f * (lo + hi);
            int c = 0;
            for (int i = threadIdx.x; i < V; i += NT) c += l[i] >= mid;
            c = bred_count(c);
            if (c >= sp.top_k) lo = mid;
            else hi = mid;
        }
        thr = lo;
    }
    if (sp.min_p > 0.f) thr = fmaxf(thr, lmax + sp.temp * logf(sp.min_p));
    if (sp.top_p < 1.f) {
        // smallest set of top tokens with mass >= top_p: bisect the logit cut c so mass(l >= c) >= top_p
        float z = 0.f;
        for (int i = threadIdx.x; i < V; i += NT)
            if (l[i] >= thr) z += expf((l[i] - lmax) * it);
        z = bred(z, false);
        float lo = thr == -FLT_MAX ? lmax - 80.f * sp.temp : thr, hi = lmax;
        for (int itn = 0; itn < 40; ++itn) {
            const float mid = 0.5f * (lo + hi);
            float m = 0.f;
            for (int i = threadIdx.x; i < V; i += NT)
                if (l[i] >= mid && l[i] >= thr) m += expf((l[i] - lmax) * it);
            m = bred(m, false);
            if (m >= sp.top_p * z) lo = mid;
            else hi = mid;
        }
        thr = fmaxf(thr, lo);
    }
    // Gumbel-max over the kept tokens, in fp64 from 52 random bits: u = (k + 0.5) / 2^52 lies in [2^-53, 1 - 2^-53],
    // never 0 or 1, so the noise -log(-log u) is finite and reaches 36.7 (a token 36 nats below the top keeps its
    // chance). Fixed 2026-12-09: the old fp32 draw from 24 bits rounded the top u to 1.0 (+inf noise: a uniformly
    // random token won ~1.5% of draws over 248K tokens) and could not exceed 16.6 otherwise.
    double bv = -DBL_MAX;
    int bi = amax;
    const double itd = (double)it;
    for (int i = threadIdx.x; i < V; i += NT) {
        // the noise lies in [-3.6, 36.7]: a token more than 40.4 nats below the top can never beat the draw of the
        // top token, so skipping it changes no result (and saves its two fp64 logs)
        if (l[i] < thr || (double)(l[i] - lmax) * itd < -40.5) continue;
        const uint64_t h = mix64(seed * 0x9E3779B97F4A7C15ull + (uint64_t)r * 0x100000001B3ull + (uint64_t)i);
        const double u = ((double)(h >> 12) + 0.5) * (1.0 / 4503599627370496.0);
        const double g = (double)(l[i] - lmax) * itd - log(-log(u));
        if (g > bv) {
            bv = g;
            bi = i;
        }
    }
    bargmax_d(bv, bi, &s_bvd, &s_bi);
    if (threadIdx.x == 0) out_tok[r] = s_bi;
}

}  // namespace

__global__ void k_penalize(float* logits, int rows, int V, RowPen p) {
    const int r = threadIdx.x;
    if (r < rows && p.tok[r] >= 0 && p.tok[r] < V) logits[(size_t)r * V + p.tok[r]] -= p.val[r];
}

void penalize_rows(float* logits, int rows, int V, const RowPen& p, cudaStream_t st) {
    k_penalize<<<1, 32, 0, st>>>(logits, rows, V, p);
}

void sample_rows(const float* logits, int rows, int V, const SampleParams& sp, uint64_t seed, int* out_tok,
                 float* out_p, cudaStream_t st) {
    k_sample<<<rows, NT, 0, st>>>(logits, V, sp, seed, out_tok, out_p);
}

}  // namespace solo
