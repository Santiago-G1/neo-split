// mg_df2.cuh (21 Dec 2026): Muse Glimmer 1.5's DFlash 2 drafter (Meta's GGUF: 5 layers of the target's width, block 16, selector of rank
// 256) in engine-mg. The arithmetic follows llama.cpp's src/models/dflash.cpp + dflash2.cpp and our reference tools/df2/df2_mg_torch.py;
// the attention, its join and the top-16 come from our engine-inkling2 (ink2_dflash2.cuh).
//  - split over the two cards as the target is: card c has query heads 16 c .., KV heads 4 c .., half of the FFN, half of fc's rows; the
//    partials of Wo / Wdown (and fc's halves) are exchanged as k_join does it; both cards keep the same residual
//  - context: per committed position the inputs of the target's layers 2, 14, 26, 38, 50: x = rms(fc . f) * enc_norm; a layer keeps
//    K = rope(rms(k_proj x) k_norm) and V = v_proj x in a ring of D2RING rows (sliding window 2048)
//  - block: [the anchor, the mask token x R - 1] at P .. P + R - 1, no causal mask, each sublayer between two 2-tap grouped convolutions
//  - head: the target's output rows (raw logits), a top-16 a card; the host merges them and walks the selector's lattice
#pragma once
#include "mg_lr.cuh"

namespace mg {

constexpr int D2L = 5, D2H = QHC, D2KV = 4, D2G = 16, D2NG = N / D2G, D2DYN = 4 * D2NG, D2K = 16, D2R = 256, DBLK = WMAXB;
constexpr int D2WIN = 2048, D2RING = 3072, D2KC = 32, D2QKV = QC + 2 * D2KV * HD, D2FC = 5 * N, D2MASK = 201818, D2SEG = 13;
static_assert(D2H / D2KV == 4, "k_d2_attn: 4 query heads a KV head");
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// f16 weights, rows (a multiple of 32) x N, IL32 (8 weights a lane, 32 rows side by side): y[seg][t][row], D2SEG column parts, one warp a
// block (a lane = a row), x staged as f16; f16 sums of 64 columns, then f32
template <int TT>
__global__ void __launch_bounds__(32) k_d2_hmv(const uint4* __restrict__ W, int rows, const float* __restrict__ x, float* __restrict__ y) {
    constexpr int NC8 = N / 8 / D2SEG;   // 208 pieces of 8 columns
    __shared__ __align__(16) uint4 xs[NC8 * TT];
    const int lane = threadIdx.x, g = blockIdx.x, seg = blockIdx.y;
    for (int i = lane; i < NC8 * TT; i += 32) {
        const int t = i % TT, c = (seg * NC8 + i / TT) * 8;
        const float4 a = __ldg((const float4*) (x + (size_t) t * N + c)), b = __ldg((const float4*) (x + (size_t) t * N + c + 4));
        xs[i] = make_uint4(pk_h2(a.z, a.w), pk_h2(b.x, b.y), pk_h2(b.z, b.w), pk_h2(a.x, a.y));   // a quarter turn (the register banks)
    }
    __syncthreads();
    float s[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) s[t] = 0.f;
    const uint4* w0 = W + ((size_t) g * (N / 8) + seg * NC8) * 32 + lane;
    for (int k = 0; k < NC8; k += 8) {
        uint4 w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = __ldg(w0 + (k + j) * 32);
        half2 h[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) h[t] = as_h2(0u);
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const uint4 v = xs[(k + j) * TT + t];
                h[t] = __hfma2(as_h2(w[j].x), as_h2(v.w), h[t]);
                h[t] = __hfma2(as_h2(w[j].y), as_h2(v.x), h[t]);
                h[t] = __hfma2(as_h2(w[j].z), as_h2(v.y), h[t]);
                h[t] = __hfma2(as_h2(w[j].w), as_h2(v.z), h[t]);
            }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float2 f = __half22float2(h[t]);
            s[t] += f.x + f.y;
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) y[((size_t) seg * TT + t) * rows + g * 32 + lane] = s[t];
}
// y[t][r] = the D2SEG parts' sum
__global__ void k_d2_seg(const float* __restrict__ p, int rows, int T, float* __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, n = rows * T;
    if (i >= n) return;
    float a = p[i];
#pragma unroll
    for (int s = 1; s < D2SEG; ++s) a += p[(size_t) s * n + i];
    y[i] = a;
}
// the convolution of R rows: out[t][e] = (b[0][e] + d[t][side][0][e/16]) y[t][e] + (t >= 1: (b[1][e] + d[t][side][1][e/16]) y[t-1][e]);
// d = the rows' projections [R][2 sides][2 taps][D2NG], b = the side's base kernel [2 taps][N]
__global__ void k_d2_conv(const float* __restrict__ y, const float* __restrict__ d, const float* __restrict__ b, int side, float* __restrict__ out) {
    const int t = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= N) return;
    const float* dt = d + (size_t) t * D2DYN + side * 2 * D2NG;
    float o = (b[e] + dt[e / D2G]) * y[(size_t) t * N + e];
    if (t > 0) o += (b[N + e] + dt[D2NG + e / D2G]) * y[(size_t) (t - 1) * N + e];
    out[(size_t) t * N + e] = o;
}
// q, k heads of the rows: rms (eps 1e-5) * norm, NeoX RoPE (pairs i, i + 64); K and V to the ring (f16). Grid (heads, T) blocks of 128:
// heads 0 .. nq - 1 are q's (in place), then D2KV of k. row: q | k | v floats (nq = 0: k | v only), stride apart
template <int NSEG>
__global__ void __launch_bounds__(HD) k_d2_heads(float* __restrict__ qkv, int stride, int nq, const float* __restrict__ qw, const float* __restrict__ kw,
                                                 int pos0, float base, __half* __restrict__ Kc, __half* __restrict__ Vc, size_t ss = 0) {
    __shared__ float red[32], sv[HD];
    const int h = blockIdx.x, t = threadIdx.x, pos = pos0 + blockIdx.y;
    float* row = qkv + (size_t) blockIdx.y * stride;
    auto pt = [&](int i) {
        float a[NSEG];
#pragma unroll
        for (int s = 0; s < NSEG; ++s) a[s] = row[(size_t) s * ss + i];
#pragma unroll
        for (int s = 1; s < NSEG; ++s) a[0] += a[s];
        return a[0];
    };
    float* x = row + h * HD;
    const float* w = h < nq ? qw : kw;
    float val = pt(h * HD + t);
    val = val * rsqrtf(block_sum(val * val, red) / HD + EPS) * w[t];
    sv[t] = val;
    __syncthreads();
    const int j = t & 63;
    const float th = (float) pos * powf(base, -2.0f * j / HD), cs = cosf(th), sn = sinf(th);
    const float a = sv[j], b = sv[j + 64];
    val = t < 64 ? a * cs - b * sn : a * sn + b * cs;
    if (h < nq) {
        x[t] = val;
    } else {
        const int g = h - nq;
        const size_t r = ((size_t) (pos % D2RING) * D2KV + g) * HD + t;
        Kc[r] = __float2half(val);
        Vc[r] = __float2half(pt((nq + D2KV + g) * HD + t));
    }
}
// the exchange of R rows of partials (words of value and count, as k_join), then: conv (the output side of a sublayer): x += conv(s);
// else x = s. xn = rms(x) * wn. Grid R blocks of 1024
__global__ void __launch_bounds__(1024) k_d2_join(const float* __restrict__ part, Xch X, unsigned k, int c, const float* __restrict__ d,
                                                  const float* __restrict__ b, float* __restrict__ x, const float* __restrict__ wn,
                                                  float* __restrict__ xn, int nseg = 1, size_t sst = 0) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    auto pt = [&](size_t i) {
        float a = part[i];
        for (int s = 1; s < nseg; ++s) a += part[(size_t) s * sst + i];
        return a;
    };
    const size_t base = (size_t) (k % XSLOTS) * X.slot + (size_t) t * N, row = (size_t) t * N;
    constexpr int PT = (N + 1023) / 1024;
    for (int j = 0; j < PT; ++j) {
        const int i = threadIdx.x + 1024 * j;
        if (i < N) X.send[base + i] = ((unsigned long long) (k + 1) << 32) | __float_as_uint(pt(row + i));
    }
    float s[PT], ss = 0.f;
    const float* dt = d ? d + (size_t) t * D2DYN + 2 * D2NG : nullptr;
#pragma unroll
    for (int j = 0; j < PT; ++j) {
        const int i = threadIdx.x + 1024 * j;
        s[j] = 0.f;
        if (i < N) {
            const float o = x_wait(X.recv, base + i, k), m = pt(row + i);
            float v = c == 0 ? m + o : o + m;
            if (d) {
                v *= b[i] + dt[i / D2G];
                if (t > 0) {
                    const float o1 = x_wait(X.recv, base - N + i, k), m1 = pt(row - N + i);
                    v += (b[N + i] + dt[D2NG + i / D2G]) * (c == 0 ? m1 + o1 : o1 + m1);
                }
                v += x[row + i];
            }
            x[row + i] = v;
            s[j] = v;
            ss = fmaf(v, v, ss);
        }
    }
    const float sc = rsqrtf(block_sum(ss, red) / N + EPS);
#pragma unroll
    for (int j = 0; j < PT; ++j) {
        const int i = threadIdx.x + 1024 * j;
        if (i < N) xn[row + i] = s[j] * sc * wn[i];
    }
}
// the drafter's sublayer end, rows of a block: each card convolves its own partial (the convolution is linear), then the exchange as
// k_joinp; x += the sum; xn = rms(x) wn (f32, for the next projection). d = null: x = the sum (fc's halves). Grid R blocks of 1024
template <int W, int NSEG>
__global__ void __launch_bounds__(1024) k_d2_joinp(const float* __restrict__ part, size_t ss, XchF X, Xch XW, unsigned k, int c,
                                                   const float* __restrict__ d, const float* __restrict__ b, float* __restrict__ x,
                                                   const float* __restrict__ wn, float* __restrict__ xn) {
    constexpr int J = XM<W>::P;
    __shared__ float red[32];
    const int t = blockIdx.x, u = threadIdx.x;
    const size_t row = (size_t) t * N, slot = W == 1 ? (size_t) (k % XSLOTS) * XW.slot + row : (size_t) (k % XSLOTS) * WMAXB * N + row;
    const float* dt = d ? d + (size_t) t * D2DYN + 2 * D2NG : nullptr;
    auto pt = [&](size_t i) {
        float a[NSEG];
#pragma unroll
        for (int s = 0; s < NSEG; ++s) a[s] = __ldg(part + (size_t) s * ss + i);
#pragma unroll
        for (int s = 1; s < NSEG; ++s) a[0] += a[s];
        return a[0];
    };
    float v[J][W], sq = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = 0.f;
            if (i >= N) continue;
            v[j][w] = pt(row + i + w);
            if (d) {
                v[j][w] *= b[i + w] + dt[i / D2G];
                if (t > 0) v[j][w] += (b[N + i + w] + dt[D2NG + i / D2G]) * pt(row - N + i + w);
            }
        }
        if (i < N) x_send<W>(X.send, XW.send, slot + i, v[j], k);
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
        float o[W];
        x_recv<W>(X.recv, XW.recv, slot + i, o, k);
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = c == 0 ? v[j][w] + o[w] : o[w] + v[j][w];
            if (d) v[j][w] += x[row + i + w];
            sq = fmaf(v[j][w], v[j][w], sq);
        }
#pragma unroll
        for (int w = 0; w < W; ++w) x[row + i + w] = v[j][w];
    }
    const float sc = rsqrtf(block_sum(sq, red) / N + EPS);
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i < N) {
            const float4 ww = *(const float4*) (wn + i);
            *(float4*) (xn + row + i) = make_float4(v[j][0] * sc * ww.x, v[j][1] * sc * ww.y,
                                                    v[j][2] * sc * ww.z, v[j][3] * sc * ww.w);
        }
    }
}

// bf16 version of k_d2_joinp (MG_D2_BF16): half the exchange bytes, same thread mapping as k_joinp16 (W=4, J=2)
__device__ __forceinline__ unsigned mg_bf16_bits(float x) {
    unsigned u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}
template <int NSEG>
__global__ void __launch_bounds__(1024) k_d2_joinp_bf16(const float* __restrict__ part, size_t ss, XchF X, unsigned k, int c,
                                                         const float* __restrict__ d, const float* __restrict__ b, float* __restrict__ x,
                                                         const float* __restrict__ wn, float* __restrict__ xn) {
    constexpr int W = 4, J = 2;
    __shared__ float red[32];
    const int t = blockIdx.x, u = threadIdx.x;
    const size_t row = (size_t) t * N;
    const size_t slot = (size_t) (k % XSLOTS) * WMAXB * (N / 4) + (size_t) t * (N / 4);
    const float* dt = d ? d + (size_t) t * D2DYN + 2 * D2NG : nullptr;
    float v[J][W], sq = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
        float4 a[NSEG];
#pragma unroll
        for (int s = 0; s < NSEG; ++s) a[s] = __ldg((const float4*) (part + (size_t) s * ss + row + i));
#pragma unroll
        for (int s = 1; s < NSEG; ++s) {
            a[0].x += a[s].x; a[0].y += a[s].y; a[0].z += a[s].z; a[0].w += a[s].w;
        }
        float4 vv = a[0];
        if (d) {
            const float4 bc = __ldg((const float4*) (b + i));
            const float dc = dt[i / D2G];
            vv.x *= bc.x + dc; vv.y *= bc.y + dc; vv.z *= bc.z + dc; vv.w *= bc.w + dc;
            if (t > 0) {
                float4 pv[NSEG];
#pragma unroll
                for (int s = 0; s < NSEG; ++s) pv[s] = __ldg((const float4*) (part + (size_t) s * ss + row - N + i));
#pragma unroll
                for (int s = 1; s < NSEG; ++s) {
                    pv[0].x += pv[s].x; pv[0].y += pv[s].y; pv[0].z += pv[s].z; pv[0].w += pv[s].w;
                }
                const float4 bp = __ldg((const float4*) (b + N + i));
                const float dp = dt[D2NG + i / D2G];
                vv.x += (bp.x + dp) * pv[0].x; vv.y += (bp.y + dp) * pv[0].y;
                vv.z += (bp.z + dp) * pv[0].z; vv.w += (bp.w + dp) * pv[0].w;
            }
        }
        v[j][0] = vv.x; v[j][1] = vv.y; v[j][2] = vv.z; v[j][3] = vv.w;
        const unsigned long long w = (unsigned long long) (mg_bf16_bits(v[j][0]) | (mg_bf16_bits(v[j][1]) << 16)) |
                                     ((unsigned long long) (mg_bf16_bits(v[j][2]) | (mg_bf16_bits(v[j][3]) << 16)) << 32);
        ((unsigned long long*) X.send)[slot + (size_t) i / 4] = w;
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
        volatile unsigned long long* q = (volatile unsigned long long*) X.recv + slot + (size_t) i / 4;
        unsigned long long w = q[0];
        const long long t0 = clock64();
        while ((unsigned) w == XNIL || (unsigned) (w >> 32) == XNIL) {
            w = q[0];
            if (clock64() - t0 > 30000000000LL) {
                printf("mg: window exchange %u waits too long\n", k);
                __trap();
            }
        }
        q[0] = ~0ull;
        const unsigned l0 = (unsigned) w, h0 = (unsigned) (w >> 32);
        float o[4];
        o[0] = __uint_as_float((l0 & 0xffffu) << 16);
        o[1] = __uint_as_float(l0 & 0xffff0000u);
        o[2] = __uint_as_float((h0 & 0xffffu) << 16);
        o[3] = __uint_as_float(h0 & 0xffff0000u);
        const float4 xv = d ? *(const float4*) (x + row + i) : make_float4(0.f, 0.f, 0.f, 0.f);
        float vv[4];
#pragma unroll
        for (int ww = 0; ww < W; ++ww) vv[ww] = c == 0 ? v[j][ww] + o[ww] : o[ww] + v[j][ww];
        if (d) {
#pragma unroll
            for (int ww = 0; ww < W; ++ww) vv[ww] += (&xv.x)[ww];
        }
#pragma unroll
        for (int ww = 0; ww < W; ++ww) sq = fmaf(vv[ww], vv[ww], sq);
#pragma unroll
        for (int ww = 0; ww < W; ++ww) v[j][ww] = vv[ww];
        *(float4*) (x + row + i) = make_float4(vv[0], vv[1], vv[2], vv[3]);
    }
    const float sc = rsqrtf(block_sum(sq, red) / N + EPS);
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i < N) {
            const float4 ww = *(const float4*) (wn + i);
            const float4 o4 = make_float4(v[j][0] * sc * ww.x, v[j][1] * sc * ww.y, v[j][2] * sc * ww.z, v[j][3] * sc * ww.w);
            *(float4*) (xn + row + i) = o4;
        }
    }
}
// int8 version of k_d2_joinp_bf16: per-32 f32 scales (one per group of 8 lanes), int8 data in the low half of
// the row's bf16 area and the scales at words [N/4, N/4 + N/32).
__device__ __forceinline__ void d2_x_send8_4(float* send, size_t row32, size_t at32, const float* v,
                                             float* ssc, unsigned bidx) {
    const unsigned lane = threadIdx.x & 31;
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
    const float sc = m > 0.f ? m / 127.f : 0.f;
    unsigned w = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q = sc > 0.f ? __float2int_rn(v[k] / sc) : 0;
        q = max(-127, min(127, q));
        w |= ((unsigned) (q + 127)) << (8 * k);
    }
    ((unsigned*) send)[row32 + at32] = w;
    if ((lane & 7) == 0) ssc[bidx] = sc;
}
__device__ __forceinline__ void d2_x_recv8_4(float* recv, size_t row32, size_t at32, float* o, float sc) {
    volatile unsigned* qd = (volatile unsigned*) recv + row32 + at32;
    unsigned w = qd[0];
    const long long t0 = clock64();
    while (w == XNIL16) {
        w = qd[0];
        if (clock64() - t0 > 30000000000LL) { printf("mg: window int8 exchange waits too long\n"); __trap(); }
    }
    qd[0] = ~0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = (float) ((int) ((w >> (8 * k)) & 0xff) - 127) * sc;
}
template <int NSEG>
__global__ void __launch_bounds__(1024) k_d2_joinp_i8(const float* __restrict__ part, size_t ss, XchF X, unsigned k, int c,
                                                      const float* __restrict__ d, const float* __restrict__ b, float* __restrict__ x,
                                                      const float* __restrict__ wn, float* __restrict__ xn) {
    constexpr int W = 4, J = 2;
    __shared__ float red[32];
    __shared__ float ssc[N / 32];
    const int t = blockIdx.x, u = threadIdx.x;
    const size_t row = (size_t) t * N;
    const size_t row32 = (size_t) (k % XSLOTS) * WMAXB * (N / 2) + (size_t) t * (N / 2);
    const float* dt = d ? d + (size_t) t * D2DYN + 2 * D2NG : nullptr;
    float v[J][W], sq = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
        float4 a[NSEG];
#pragma unroll
        for (int s = 0; s < NSEG; ++s) a[s] = __ldg((const float4*) (part + (size_t) s * ss + row + i));
#pragma unroll
        for (int s = 1; s < NSEG; ++s) {
            a[0].x += a[s].x; a[0].y += a[s].y; a[0].z += a[s].z; a[0].w += a[s].w;
        }
        float4 vv = a[0];
        if (d) {
            const float4 bc = __ldg((const float4*) (b + i));
            const float dc = dt[i / D2G];
            vv.x *= bc.x + dc; vv.y *= bc.y + dc; vv.z *= bc.z + dc; vv.w *= bc.w + dc;
            if (t > 0) {
                float4 pv[NSEG];
#pragma unroll
                for (int s = 0; s < NSEG; ++s) pv[s] = __ldg((const float4*) (part + (size_t) s * ss + row - N + i));
#pragma unroll
                for (int s = 1; s < NSEG; ++s) {
                    pv[0].x += pv[s].x; pv[0].y += pv[s].y; pv[0].z += pv[s].z; pv[0].w += pv[s].w;
                }
                const float4 bp = __ldg((const float4*) (b + N + i));
                const float dp = dt[D2NG + i / D2G];
                vv.x += (bp.x + dp) * pv[0].x; vv.y += (bp.y + dp) * pv[0].y;
                vv.z += (bp.z + dp) * pv[0].z; vv.w += (bp.w + dp) * pv[0].w;
            }
        }
        v[j][0] = vv.x; v[j][1] = vv.y; v[j][2] = vv.z; v[j][3] = vv.w;
        d2_x_send8_4(X.send, row32, (size_t) i / 4, &v[j][0], ssc, (unsigned) (i >> 5));
    }
    __syncthreads();
    if (u < N / 32) {
        const size_t so = row32 + N / 4 + u;
        ((float*) X.send)[so] = ssc[u];
        volatile unsigned* qs = (volatile unsigned*) X.recv + so;
        unsigned sw = qs[0];
        const long long ts = clock64();
        while (sw == XNIL16) {
            sw = qs[0];
            if (clock64() - ts > 30000000000LL) { printf("mg: window int8 scale waits too long\n"); __trap(); }
        }
        qs[0] = ~0u;
        ssc[u] = __uint_as_float(sw);
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
        float o[4];
        d2_x_recv8_4(X.recv, row32, (size_t) i / 4, o, ssc[i >> 5]);
        const float4 xv = d ? *(const float4*) (x + row + i) : make_float4(0.f, 0.f, 0.f, 0.f);
        float vv[4];
#pragma unroll
        for (int ww = 0; ww < W; ++ww) vv[ww] = c == 0 ? v[j][ww] + o[ww] : o[ww] + v[j][ww];
        if (d) {
#pragma unroll
            for (int ww = 0; ww < W; ++ww) vv[ww] += (&xv.x)[ww];
        }
#pragma unroll
        for (int ww = 0; ww < W; ++ww) sq = fmaf(vv[ww], vv[ww], sq);
#pragma unroll
        for (int ww = 0; ww < W; ++ww) v[j][ww] = vv[ww];
        *(float4*) (x + row + i) = make_float4(vv[0], vv[1], vv[2], vv[3]);
    }
    const float sc = rsqrtf(block_sum(sq, red) / N + EPS);
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i < N)
#pragma unroll
            for (int w = 0; w < W; ++w) xn[row + i + w] = v[j][w] * sc * wn[i + w];
    }
}
// the input side:// the input side: the convolution of the rows xn with their projections (D2SEG parts, dp; their sum also into d for the output side),
// straight into the product's vectors. Grid R blocks of 1024
__global__ void __launch_bounds__(1024) k_d2_convp(const float* __restrict__ y, const float* __restrict__ dp, int R, const float* __restrict__ b,
                                                   float* __restrict__ d, LrX P) {
    __shared__ float ds[D2DYN];
    __shared__ float red[32];
    const int t = blockIdx.x, u = threadIdx.x, base = 64 * (u >> 3) + 4 * (u & 7);
    const bool on = u < N / 8;
    for (int i4 = u; i4 < D2DYN / 4; i4 += 1024) {
        const int i = 4 * i4;
        float4 a = *(const float4*) (dp + (size_t) t * D2DYN + i);
#pragma unroll
        for (int s = 1; s < D2SEG; ++s) {
            const float4 p = *(const float4*) (dp + ((size_t) s * R + t) * D2DYN + i);
            a.x += p.x; a.y += p.y; a.z += p.z; a.w += p.w;
        }
        *(float4*) (ds + i) = a;
        *(float4*) (d + (size_t) t * D2DYN + i) = a;
    }
    __syncthreads();
    float4 v[2];
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = base + 32 * j;
        v[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (!on) continue;
        const float d0 = ds[i / D2G], d1 = ds[D2NG + i / D2G];
        const float4 b0 = __ldg((const float4*) (b + i));
        v[j] = f4mul(*(const float4*) (y + (size_t) t * N + i), make_float4(b0.x + d0, b0.y + d0, b0.z + d0, b0.w + d0));
        if (t > 0) {
            const float4 b1 = __ldg((const float4*) (b + N + i));
            v[j] = f4add(v[j], f4mul(*(const float4*) (y + (size_t) (t - 1) * N + i), make_float4(b1.x + d1, b1.y + d1, b1.z + d1, b1.w + d1)));
        }
        mx = fmaxf(mx, f4max(v[j]));
    }
    mx = block_max(mx, red);
    lr_store(P, t, NBN, u, on, v[0], v[1], mx);
}
// rows 1 .. R - 1 of the block: the mask token's
__global__ void k_d2_mask(const float* __restrict__ m, int R, float* __restrict__ x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (R - 1) * N) x[N + i] = m[i % N];
}
// fc's own rows of the card into full rows (the other half zero): the exchange's sum then puts the halves together
__global__ void k_d2_half(const float* __restrict__ h, int T, int c, float* __restrict__ part, int nseg = 1, size_t ss = 0) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * N) return;
    const int t = (int) (i / N), e = (int) (i % N), r = e - c * (N / 2);
    float a = 0.f;
    if (r >= 0 && r < N / 2)
        for (int s = 0; s < nseg; ++s) a += h[(size_t) s * ss + (size_t) t * (N / 2) + r];
    part[i] = a;
}
// the features of tap k: x [T][N] -> f [T][5][N] (f32 for a window, f16 for a read chunk)
__global__ void k_d2_feat(const float* __restrict__ x, int T, int k, float* __restrict__ f, __half* __restrict__ f16) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * N) return;
    const size_t o = (i / N * 5 + k) * N + i % N;
    if (f) f[o] = x[i];
    if (f16) f16[o] = __float2half(x[i]);
}
// the block's attention, a part of D2KC keys of one KV head for all R rows x 4 query heads at once (the keys and values are read once):
// keys j in [j0, j0 + D2KC) of the ring (row j % D2RING), row t sees lo + t <= j < hi (lo = P - 2047, hi = P + R); out (m, l, acc[HD])
// per (t, head, part). Threads: 8 warps; scores lane = key, warp w = queries 4w..4w+3 (query = t * 4 + head in the group)
__global__ void __launch_bounds__(256) k_d2_attn(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
                                                 int lo, int hi, int R, float* __restrict__ part, int nparts) {
    __shared__ __align__(16) float qs[DBLK * 4][HD];   // 16 KB
    __shared__ __align__(16) __half ks[D2KC][HD + 2];   // padded: lane j reads row j, banks apart
    __shared__ __align__(16) __half vs[D2KC][HD];
    __shared__ float ps[DBLK * 4][D2KC];
    const int p = blockIdx.x, g = blockIdx.y, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const int j0 = max(0, lo) + p * D2KC, j1 = min(hi, j0 + D2KC), nq = R * 4;
    for (int i = tid; i < nq * HD; i += 256) {   // q row t, head g * 4 + h: q[t][g * 4 + h][d]
        const int qi = i / HD, dd = i % HD;
        qs[qi][dd] = q[(size_t) (qi >> 2) * D2QKV + (g * 4 + (qi & 3)) * HD + dd];
    }
    for (int i = tid; i < D2KC * HD / 2; i += 256) {
        const int jj = i / (HD / 2), dd = (i % (HD / 2)) * 2, j = j0 + jj;
        __half2 kv = __float2half2_rn(0.0f), vv = kv;
        if (j < j1) {
            const size_t r = (size_t) (j % D2RING) * (D2KV * HD) + g * HD + dd;
            kv = *(const __half2*) (kc + r);
            vv = *(const __half2*) (vc + r);
        }
        *(__half2*) &ks[jj][dd] = kv;
        *(__half2*) &vs[jj][dd] = vv;
    }
    __syncthreads();
    const float sc = 1.0f / sqrtf((float) HD);
    for (int qq = 0; qq < 4; ++qq) {
        const int qi = w * 4 + qq;
        if (qi >= nq) break;
        const int j = j0 + l, t = qi >> 2;
        float s = -INFINITY;
        if (j < j1 && j >= lo + t) {
            float a = 0.0f;
#pragma unroll 8
            for (int dd = 0; dd < HD; dd += 2) {
                const float2 kf = __half22float2(*(const __half2*) &ks[l][dd]);
                a += qs[qi][dd] * kf.x + qs[qi][dd + 1] * kf.y;
            }
            s = a * sc;
        }
        const float m = warp_max(s);
        const float e = m == -INFINITY ? 0.0f : expf(s - m);
        const float sum = warp_sum(e);
        ps[qi][l] = e;
        float* o = part + (((size_t) t * D2H + g * 4 + (qi & 3)) * nparts + p) * (HD + 2);
        if (l == 0) { o[0] = m; o[1] = sum; }
    }
    __syncwarp();
    for (int qq = 0; qq < 4; ++qq) {
        const int qi = w * 4 + qq;
        if (qi >= nq) break;
        const int t = qi >> 2;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int jj = 0; jj < D2KC; ++jj) {
            const float pj = ps[qi][jj];
            const uint2 vw = *(const uint2*) &vs[jj][l * 4];   // 8 bytes a lane: no bank conflict
            const float2 v01 = __half22float2(*(const __half2*) &vw.x), v23 = __half22float2(*(const __half2*) &vw.y);
            a0 += pj * v01.x; a1 += pj * v01.y; a2 += pj * v23.x; a3 += pj * v23.y;
        }
        float* o = part + (((size_t) t * D2H + g * 4 + (qi & 3)) * nparts + p) * (HD + 2) + 2 + l * 4;
        o[0] = a0; o[1] = a1; o[2] = a2; o[3] = a3;
    }
}
__global__ void __launch_bounds__(128) k_d2_comb(const float* part, int nparts, float* out) {   // out [R][D2H][HD]
    const int t = blockIdx.y, h = blockIdx.x;
    const float* p = part + ((size_t) t * D2H + h) * nparts * (HD + 2);
    float M = -INFINITY;
    for (int i = 0; i < nparts; ++i) M = fmaxf(M, p[(size_t) i * (HD + 2)]);
    float L = 0.0f, acc = 0.0f;
    for (int i = 0; i < nparts; ++i) {
        const float* pi = p + (size_t) i * (HD + 2);
        if (pi[1] == 0.0f) continue;
        const float f = expf(pi[0] - M);
        L += pi[1] * f;
        acc += pi[2 + threadIdx.x] * f;
    }
    out[((size_t) t * D2H + h) * HD + threadIdx.x] = acc / L;
}

// a top-16 (values descending, ties: the smaller id first) of the entries [p * span, min(n, (p + 1) * span)) of row r (r = blockIdx.x,
// p = blockIdx.y; row r's entries at v + r * ldv): each thread its own top-16, then 16 rounds of a block argmax. The ids are the
// entry's index + id0, or ids_in[] at the same place. Out: [rows][gridDim.y][16]. Two passes make a row's top-16 (D2TS parts, then
// the D2TS x 16 kept): ~30 us for 7 rows of 100k instead of 1.2 ms with one block a row (27. 11.)
constexpr int D2TS = 32;
__device__ __forceinline__ bool d2_better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }
__global__ void __launch_bounds__(128) k_d2_top16(const float* __restrict__ v, const int* __restrict__ ids_in, int ldv, int n, int span, int id0,
                                                  float* __restrict__ ov, int* __restrict__ oi) {
    __shared__ float sv[128 * D2K];
    __shared__ int si[128 * D2K];
    __shared__ float rv[4];
    __shared__ int ri[4], rp[4];
    const int tid = threadIdx.x, row = blockIdx.x, p = blockIdx.y;
    const float* x = v + (size_t) row * ldv;
    const int* xi = ids_in ? ids_in + (size_t) row * ldv : nullptr;
    const int e0 = p * span, e1 = min(n, e0 + span);
    float tv[D2K];
    int ti[D2K];
#pragma unroll
    for (int k = 0; k < D2K; ++k) { tv[k] = -INFINITY; ti[k] = 0x7fffffff; }
    for (int i = e0 + tid; i < e1; i += 128) {
        const float a = x[i];
        const int id = xi ? xi[i] : i + id0;
        if (id >= 0 && d2_better(a, id, tv[D2K - 1], ti[D2K - 1])) {   // an unrolled swap chain: the list stays in registers
            float ca = a;
            int ci = id;
#pragma unroll
            for (int k = 0; k < D2K; ++k)
                if (d2_better(ca, ci, tv[k], ti[k])) {
                    const float sa = tv[k];
                    const int sj = ti[k];
                    tv[k] = ca;
                    ti[k] = ci;
                    ca = sa;
                    ci = sj;
                }
        }
    }
#pragma unroll
    for (int k = 0; k < D2K; ++k) { sv[tid * D2K + k] = tv[k]; si[tid * D2K + k] = ti[k]; }
    __syncthreads();
    int head = 0;   // this thread's next unused entry (its list is sorted)
    float* o = ov + ((size_t) row * gridDim.y + p) * D2K;
    int* oid = oi + ((size_t) row * gridDim.y + p) * D2K;
    for (int r = 0; r < D2K; ++r) {
        float bv = head < D2K ? sv[tid * D2K + head] : -INFINITY;
        int bi = head < D2K ? si[tid * D2K + head] : 0x7fffffff, bp = tid;
        for (int s = 16; s; s >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, bv, s);
            const int i2 = __shfl_xor_sync(0xffffffffu, bi, s), p2 = __shfl_xor_sync(0xffffffffu, bp, s);
            if (d2_better(v2, i2, bv, bi)) { bv = v2; bi = i2; bp = p2; }
        }
        if ((tid & 31) == 0) { rv[tid >> 5] = bv; ri[tid >> 5] = bi; rp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            for (int k = 1; k < 4; ++k)
                if (d2_better(rv[k], ri[k], rv[0], ri[0])) { rv[0] = rv[k]; ri[0] = ri[k]; rp[0] = rp[k]; }
            o[r] = rv[0];
            oid[r] = ri[0] == 0x7fffffff ? -1 : ri[0];
        }
        __syncthreads();
        if (tid == rp[0]) ++head;
        __syncthreads();
    }
}

}  // namespace mg
