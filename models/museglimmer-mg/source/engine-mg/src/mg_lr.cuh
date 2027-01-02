// mg_lr.cuh (21 Dec 2026): engine-mg's product for 1..8 tokens, "a lane is a row". k_mv16 splits a row's columns over a warp's lanes: every
// lane then reads its own x from shared memory (16 bytes for 4 HFMA2) and the row ends in a warp reduction. Here a lane keeps RL whole
// rows: all 32 lanes of a warp use the SAME x (one broadcast load of shared memory), no reduction, and the weights are laid out for it:
// groups of 32 rows interleaved by 16 bytes (IL32), so every load of a warp is one run of 512 bytes. The masks of a weight word serve
// all TT tokens. The arithmetic of a 64-value quarter is k_mv16's (nibble pairs as subnormal halves, f16 chains of 8 products, then
// f32), the quarters are added one after another: the result of a token does not depend on TT, RL, WPB or TS (only on the split of
// the columns into SEG parts), so a token gets the same bits alone and in a window.
#pragma once
#include "mg_win.cuh"

namespace mg {

constexpr int WMAXB = 8;   // the most tokens a window takes (a token and 7 drafts), the rows of a drafter block
// the column parts of the products (tools/lrbench.cu): fixed, they decide the last bits; known at compile time, so a reader's loads of all parts are in
// flight together (one after another they cost ~0.5 us each, 16 to 32 a kernel, 21 Dec)
constexpr int SG_QKV = 6, SG_O = 4, SG_GU = 2, SG_D = 4, SG_HEAD = 1, SG_D2KV = 4, SG_D2FC = 5;
__device__ __forceinline__ float4 f4add(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }

// IL32: piece p (0: the header, 1..8: the nibbles) of superblock b of row 32 g + l at ((g nb + b) 9 + p) 32 + l (uint4)
__device__ __forceinline__ const uint4* il32(const uint4* W, int nb, int g, int b, int p, int l) {
    return W + (((size_t) g * nb + b) * 9 + p) * 32 + l;
}
// TT tokens, RL rows a lane, WPB warps a block, TS superblocks of x staged at a time. Grid (row blocks, SEG column parts)
// ssn: the 32-value sums of x in the scaled units (x 2^(S - 24)); un undoes the scale at the end
template <int TT, int RL, int WPB, int TS>
__global__ void __launch_bounds__(WPB * 32) k_lr(const uint4* __restrict__ W, int nrows, int nb, const uint4* __restrict__ xh,
                                                 const float* __restrict__ ssn, const float* __restrict__ un, float* __restrict__ y, int ldy,
                                                 size_t segstride) {
    constexpr int NT = WPB * 32;
    __shared__ __align__(16) uint4 xs[TS * TT * 32];   // [superblock][quarter word 8 q + wi][token]
    __shared__ __align__(16) float2 s2[TS * TT * 4];   // [superblock][quarter][token]
    const int tid = threadIdx.x, lane = tid & 31, g0 = (blockIdx.x * WPB + (tid >> 5)) * RL, ng = nrows >> 5;
    const int seg = blockIdx.y, SEG = gridDim.y, bb = (nb * seg) / SEG, be = (nb * (seg + 1)) / SEG;
    float s[RL][TT];
#pragma unroll
    for (int r = 0; r < RL; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) s[r][t] = 0.f;
    const bool live = g0 < ng;
    for (int bt = bb; bt < be; bt += TS) {
        const int nt = min(TS, be - bt);
        __syncthreads();
        for (int i = tid; i < nt * TT * 32; i += NT) {
            const int t = i % TT, j = i / TT;   // j: 32 superblock + 8 q + wi
            xs[i] = __ldg(xh + ((size_t) t * nb + bt) * 32 + j);
        }
        for (int i = tid; i < nt * TT * 4; i += NT) {
            const int t = i % TT, j = i / TT;
            s2[i] = __ldg((const float2*) ssn + ((size_t) t * nb + bt) * 4 + j);
        }
        __syncthreads();
        if (!live) continue;
        for (int ib = 0; ib < nt; ++ib) {
            uint4 hd[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) hd[r] = __ldg(il32(W, nb, min(g0 + r, ng - 1), bt + ib, 0, lane));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t w[RL][8];
#pragma unroll
                for (int r = 0; r < RL; ++r) {
                    const uint4* p = il32(W, nb, min(g0 + r, ng - 1), bt + ib, 1 + 2 * q, lane);
                    *(uint4*) &w[r][0] = __ldg(p);
                    *(uint4*) &w[r][4] = __ldg(p + 32);
                }
                half2 h[RL][TT][4];
#pragma unroll
                for (int r = 0; r < RL; ++r)
#pragma unroll
                    for (int t = 0; t < TT; ++t)
#pragma unroll
                        for (int k = 0; k < 4; ++k) h[r][t][k] = as_h2(0u);
                const uint4* xq = xs + (ib * 32 + 8 * q) * TT;
#pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    uint4 xv[TT];
#pragma unroll
                    for (int t = 0; t < TT; ++t) xv[t] = xq[wi * TT + t];
#pragma unroll
                    for (int r = 0; r < RL; ++r) {
                        // the low nibbles are q 2^-24 as they lie, the high ones q 2^-20 (undone with their scale): one shift a word
                        const uint32_t v = w[r][wi], u = v >> 8;
                        const half2 v0 = as_h2(v & 0x000F000Fu), v1 = as_h2(u & 0x000F000Fu), v2 = as_h2(v & 0x00F000F0u), v3 = as_h2(u & 0x00F000F0u);
#pragma unroll
                        for (int t = 0; t < TT; ++t) {
                            h[r][t][0] = __hfma2(v0, as_h2(xv[t].x), h[r][t][0]);
                            h[r][t][1] = __hfma2(v1, as_h2(xv[t].y), h[r][t][1]);
                            h[r][t][2] = __hfma2(v2, as_h2(xv[t].z), h[r][t][2]);
                            h[r][t][3] = __hfma2(v3, as_h2(xv[t].w), h[r][t][3]);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < RL; ++r) {
                    int sc0, m0, sc1, m1;
                    q4k_scales(hd[r], q, sc0, m0, sc1, m1);
                    const half2 dd = as_h2(hd[r].x);
                    const float2 df = __half22float2(dd);
                    const float D0 = df.x * (float) sc0, D1 = df.x * 0.0625f * (float) sc1, E0 = -df.y * (float) m0, E1 = -df.y * (float) m1;
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        const float2 f0 = __half22float2(__hadd2(h[r][t][0], h[r][t][1])), f1 = __half22float2(__hadd2(h[r][t][2], h[r][t][3]));
                        const float2 sv = s2[(ib * 4 + q) * TT + t];
                        float a = s[r][t];
                        a = fmaf(D0, f0.x + f0.y, a);
                        a = fmaf(D1, f1.x + f1.y, a);
                        a = fmaf(E0, sv.x, a);
                        s[r][t] = fmaf(E1, sv.y, a);
                    }
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int r = 0; r < RL; ++r) {
        const int row = (g0 + r) * 32 + lane;
        if (g0 + r < ng)
#pragma unroll
            for (int t = 0; t < TT; ++t) y[seg * segstride + (size_t) t * ldy + row] = s[r][t] * un[t];
    }
}
// rows (a multiple of 32) of nb superblocks from ggml's order to IL32
inline void to_il32(const uint8_t* src, int nrows, int nb, uint8_t* dst) {
    for (int g = 0; g < nrows / 32; ++g)
        for (int l = 0; l < 32; ++l) {
            const uint8_t* row = src + (size_t) (32 * g + l) * nb * QB;
            for (int b = 0; b < nb; ++b)
                for (int p = 0; p < 9; ++p) std::memcpy(dst + ((((size_t) g * nb + b) * 9 + p) * 32 + l) * 16, row + (size_t) b * QB + 16 * p, 16);
        }
}

// k_lr's vectors: as k_mv16 scales and rounds them (S = 14 - the exponent of max |x|), laid out 8 q + wi within a superblock; ssn the
// 32-value sums times 2^(S - 24), un = 2^(24 - S). STG 1: silu(gate) up of the FFN. One block of 1024 a token
struct LrX {
    uint4* xh;    // [T][nb 32]
    float* ssn;   // [T][nb 8]
    float* un;    // [T]
};
template <int STG, int NBX = NBD, int NSEG = 1>   // NBX: the most superblocks a vector may have; NSEG column parts of x0, ss floats apart
__global__ void __launch_bounds__(1024) k_lrprep(const float* __restrict__ x0, int stride, int nb, LrX P, size_t ss = 0) {
    constexpr int NT = 1024, MAXU = (NBX * 32 + NT - 1) / NT;
    __shared__ float red[32];
    const int n = nb * QK, nu = nb * 32, tid = threadIdx.x, t = blockIdx.x;
    const float* x = x0 + (size_t) t * stride;
    float4 lo[MAXU], hi[MAXU];
    float mx = 0.f;
#pragma unroll
    for (int k = 0; k < MAXU; ++k) {
        const int u = tid + k * NT;
        lo[k] = hi[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (u < nu) {
            const int base = 64 * (u >> 3) + 4 * (u & 7);
            auto rd = [&](int i) {
                float4 p[NSEG];
#pragma unroll
                for (int s = 0; s < NSEG; ++s) p[s] = __ldg((const float4*) (x + (size_t) s * ss + i));
#pragma unroll
                for (int s = 1; s < NSEG; ++s) p[0] = f4add(p[0], p[s]);
                return p[0];
            };
            auto ld = [&](int i) {
                float4 v = rd(i);
                if (STG) {
                    const float4 g = v, uu = rd(n + i);
                    v = make_float4(g.x / (1.f + expf(-g.x)) * uu.x, g.y / (1.f + expf(-g.y)) * uu.y, g.z / (1.f + expf(-g.z)) * uu.z,
                                    g.w / (1.f + expf(-g.w)) * uu.w);
                }
                return v;
            };
            lo[k] = ld(base), hi[k] = ld(base + 32);
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(lo[k].x), fabsf(lo[k].y)), fmaxf(fabsf(lo[k].z), fabsf(lo[k].w))));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(hi[k].x), fabsf(hi[k].y)), fmaxf(fabsf(hi[k].z), fabsf(hi[k].w))));
        }
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float m = red[tid];
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (tid == 0) red[0] = m;
    }
    __syncthreads();
    int e = 0;
    if (red[0] > 0.f) frexpf(red[0], &e);
    const int S = red[0] > 0.f ? 14 - e : 0;
    const float sc = ldexpf(1.f, S), sn = ldexpf(1.f, S - 24);
    if (tid == 0) P.un[t] = ldexpf(1.f, 24 - S);
#pragma unroll
    for (int k = 0; k < MAXU; ++k) {
        const int u = tid + k * NT;
        float sl = lo[k].x + lo[k].y + lo[k].z + lo[k].w, sh = hi[k].x + hi[k].y + hi[k].z + hi[k].w;
        for (int o = 1; o < 8; o <<= 1) {
            sl += __shfl_xor_sync(0xffffffffu, sl, o);
            sh += __shfl_xor_sync(0xffffffffu, sh, o);
        }
        if (u < nu) {
            if ((u & 7) == 0) *(float2*) (P.ssn + (size_t) t * nb * 8 + 2 * (u >> 3)) = make_float2(sl * sn, sh * sn);
            P.xh[(size_t) t * nu + u] = make_uint4(pk_h2(lo[k].x * sc, lo[k].z * sc), pk_h2(lo[k].y * sc, lo[k].w * sc),
                                                   pk_h2(hi[k].x * sc, hi[k].z * sc), pk_h2(hi[k].y * sc, hi[k].w * sc));
        }
    }
}
// WO (nb = 8, 2048 values): one float4 a thread, 512 threads active.
__global__ void __launch_bounds__(512) k_lrprep0_f4(const float* __restrict__ x0, int stride, int nb, LrX P) {
    __shared__ float red[16];
    const int n = nb * QK, nu = nb * 32, tid = threadIdx.x, t = blockIdx.x;
    const float* x = x0 + (size_t) t * stride;
    const float4 v = (tid < n / 4) ? __ldg((const float4*) x + tid) : make_float4(0.f, 0.f, 0.f, 0.f);
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float m = tid < (int) (blockDim.x >> 5) ? red[tid] : 0.f;
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (tid == 0) red[0] = m;
    }
    __syncthreads();
    int e = 0;
    if (red[0] > 0.f) frexpf(red[0], &e);
    const int S = red[0] > 0.f ? 14 - e : 0;
    const float sc = ldexpf(1.f, S), sn = ldexpf(1.f, S - 24);
    if (tid == 0) P.un[t] = ldexpf(1.f, 24 - S);
    float sum = v.x + v.y + v.z + v.w;
    for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const unsigned lane = tid & 31;
    const float other = __shfl_sync(0xffffffffu, sum, (lane + 8) & 31);
    const int q = tid >> 4, j = tid & 7;
    if (tid < n / 4) {
        const int u = q * 8 + j;
        if ((tid & 15) == 0) *(float2*) (P.ssn + (size_t) t * nb * 8 + 2 * q) = make_float2(sum * sn, other * sn);
        const uint2 w = make_uint2(pk_h2(v.x * sc, v.z * sc), pk_h2(v.y * sc, v.w * sc));
        uint2* dst = (uint2*) &P.xh[(size_t) t * nu + u];
        if (tid & 8) dst[1] = w; else dst[0] = w;
    }
}
// STG 1 (FFN silu) with the vector split into B blocks per token: each block does 1 unit of 8 values a thread,
// then a device-wide barrier over its token's B blocks joins the maxima. Same arithmetic and output as k_lrprep.
template <int STG, int NBX, int NSEG>
__global__ void __launch_bounds__(1024) k_lrprep_split(const float* __restrict__ x0, int stride, int nb, LrX P,
                                                       size_t ss, float* __restrict__ mxbuf, unsigned* __restrict__ bars) {
    constexpr int NT = 1024;
    __shared__ float red[32];
    const int n = nb * QK, nu = nb * 32, tid = threadIdx.x, t = blockIdx.y, b = blockIdx.x, B = gridDim.x;
    const int chunk = (((nu + B - 1) / B) + 7) & ~7;
    const int u0 = b * chunk, u1 = min(nu, u0 + chunk);
    const float* x = x0 + (size_t) t * stride;
    const int u = u0 + tid;
    float4 lo = make_float4(0.f, 0.f, 0.f, 0.f), hi = make_float4(0.f, 0.f, 0.f, 0.f);
    float mx = 0.f;
    if (u < u1) {
        const int base = 64 * (u >> 3) + 4 * (u & 7);
        auto rd = [&](int i) {
            float4 p[NSEG];
#pragma unroll
            for (int s = 0; s < NSEG; ++s) p[s] = __ldg((const float4*) (x + (size_t) s * ss + i));
#pragma unroll
            for (int s = 1; s < NSEG; ++s) p[0] = f4add(p[0], p[s]);
            return p[0];
        };
        auto ld = [&](int i) {
            float4 v = rd(i);
            if (STG) {
                const float4 g = v, uu = rd(n + i);
                v = make_float4(g.x / (1.f + expf(-g.x)) * uu.x, g.y / (1.f + expf(-g.y)) * uu.y,
                                g.z / (1.f + expf(-g.z)) * uu.z, g.w / (1.f + expf(-g.w)) * uu.w);
            }
            return v;
        };
        lo = ld(base), hi = ld(base + 32);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(lo.z), fabsf(lo.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(hi.x), fabsf(hi.y)), fmaxf(fabsf(hi.z), fabsf(hi.w))));
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float m = red[tid];
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (tid == 0) red[0] = m;
    }
    __syncthreads();
    if (tid == 0) {
        mxbuf[t * B + b] = red[0];
        __threadfence();
        atomicAdd(&bars[t * 2], 1u);
        while (atomicAdd(&bars[t * 2], 0u) < (unsigned) B) { }
        __threadfence();
        float gm = 0.f;
        for (int i = 0; i < B; ++i) gm = fmaxf(gm, mxbuf[t * B + i]);
        red[0] = gm;
        unsigned d = atomicAdd(&bars[t * 2 + 1], 1u);
        if (d == (unsigned) B - 1) { bars[t * 2] = 0u; bars[t * 2 + 1] = 0u; }
    }
    __syncthreads();
    int e = 0;
    if (red[0] > 0.f) frexpf(red[0], &e);
    const int S = red[0] > 0.f ? 14 - e : 0;
    const float sc = ldexpf(1.f, S), sn = ldexpf(1.f, S - 24);
    if (tid == 0 && b == 0) P.un[t] = ldexpf(1.f, 24 - S);
    float sl = lo.x + lo.y + lo.z + lo.w, sh = hi.x + hi.y + hi.z + hi.w;
    for (int o = 1; o < 8; o <<= 1) {
        sl += __shfl_xor_sync(0xffffffffu, sl, o);
        sh += __shfl_xor_sync(0xffffffffu, sh, o);
    }
    if (u < u1) {
        if ((u & 7) == 0) *(float2*) (P.ssn + (size_t) t * nb * 8 + 2 * (u >> 3)) = make_float2(sl * sn, sh * sn);
        P.xh[(size_t) t * nu + u] = make_uint4(pk_h2(lo.x * sc, lo.z * sc), pk_h2(lo.y * sc, lo.w * sc),
                                               pk_h2(hi.x * sc, hi.z * sc), pk_h2(hi.y * sc, hi.w * sc));
    }
}

// ---- the window's exchange (21 Dec 2026, evening): plain floats, four a store, no counts: a float of the inbox that is not XNIL (a NaN
// pattern no product makes) has arrived; the reader puts XNIL back. The other card writes this slot again only two exchanges later,
// after it has had this card's next partials, which a later kernel sends: the reset is always done by then. Half the bytes of k_join's
// words. The kernel also makes the next product's vector (k_lrprep's work) from the new residual: one launch instead of two.
constexpr unsigned XNIL = 0xFFFFFFFFu;
struct XchF {
    float* send;     // the other card's inbox [XSLOTS][WMAXB][N]
    float* recv;     // this card's
};
__device__ __forceinline__ float4 f4mul(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
__device__ __forceinline__ float4 f4scale(float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }
__device__ __forceinline__ float f4sq(float4 a, float s) { return fmaf(a.w, a.w, fmaf(a.z, a.z, fmaf(a.y, a.y, fmaf(a.x, a.x, s)))); }
__device__ __forceinline__ float f4max(float4 a) { return fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))); }
// the largest of a block's values (32 warps), a barrier each side
__device__ __forceinline__ float block_max(float mx, float* red) {
    const int tid = threadIdx.x;
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float m = tid < (int) (blockDim.x >> 5) ? red[tid] : 0.f;
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (tid == 0) red[0] = m;
    }
    __syncthreads();
    const float r = red[0];
    __syncthreads();
    return r;
}
// one unit (lo: values base .. + 3, hi: base + 32 ..) of token t's vector to P, scaled by the vector's max mx (k_lrprep's layout)
__device__ __forceinline__ void lr_store(LrX P, int t, int nb, int u, bool on, float4 lo, float4 hi, float mx) {
    int e = 0;
    if (mx > 0.f) frexpf(mx, &e);
    const int S = mx > 0.f ? 14 - e : 0;
    const float sc = ldexpf(1.f, S), sn = ldexpf(1.f, S - 24);
    if (u == 0) P.un[t] = ldexpf(1.f, 24 - S);
    float sl = lo.x + lo.y + lo.z + lo.w, sh = hi.x + hi.y + hi.z + hi.w;
    for (int o = 1; o < 8; o <<= 1) {
        sl += __shfl_xor_sync(0xffffffffu, sl, o);
        sh += __shfl_xor_sync(0xffffffffu, sh, o);
    }
    if (!on) return;
    if ((u & 7) == 0) *(float2*) (P.ssn + (size_t) t * nb * 8 + 2 * (u >> 3)) = make_float2(sl * sn, sh * sn);
    P.xh[(size_t) t * nb * 32 + u] = make_uint4(pk_h2(lo.x * sc, lo.z * sc), pk_h2(lo.y * sc, lo.w * sc), pk_h2(hi.x * sc, hi.z * sc), pk_h2(hi.y * sc, hi.w * sc));
}
// The way the floats travel (tools/p2pbench.cu): W floats a store, a warp's lanes side by side (W 1: k_join's words, value and count).
// A thread keeps the places W (u + 1024 j), j < XP<W>
template <int W> struct XM;
template <> struct XM<1> { static constexpr int P = 7; };
template <> struct XM<2> { static constexpr int P = 4; };
template <> struct XM<4> { static constexpr int P = 2; };
template <int W>
__device__ __forceinline__ void x_send(float* send, unsigned long long* sendw, size_t at, const float* v, unsigned k) {
    if (W == 1) sendw[at] = ((unsigned long long) (k + 1) << 32) | __float_as_uint(v[0]);
    else   // one 64-bit integer a store: written as float2 / float4 the compiler split it into 4-byte stores with holes between the
           // lanes, which PCIe carries one by one (45 us a row instead of 4; 21 Dec, tools/joinbench.cu)
#pragma unroll
        for (int h = 0; h < W; h += 2)
            *(unsigned long long*) (send + at + h) = ((unsigned long long) __float_as_uint(v[h + 1]) << 32) | __float_as_uint(v[h]);
}
template <int W>
__device__ __forceinline__ void x_recv(float* recv, const unsigned long long* recvw, size_t at, float* o, unsigned k) {
    if (W == 1) {
        o[0] = x_wait(recvw, at, k);
        return;
    }
    const long long t0 = clock64();
#pragma unroll
    for (int h = 0; h < W; h += 2) {
        volatile unsigned long long* q = (volatile unsigned long long*) (recv + at + h);
        unsigned long long a = q[0];
        while ((unsigned) a == XNIL || (unsigned) (a >> 32) == XNIL) {
            a = q[0];
            if (clock64() - t0 > 30000000000LL) {
                printf("mg: window exchange %u waits too long\n", k);
                __trap();
            }
        }
        o[h] = __uint_as_float((unsigned) a), o[h + 1] = __uint_as_float((unsigned) (a >> 32));
        q[0] = ~0ull;
    }
}
constexpr unsigned XNIL16 = 0xFFFFFFFFu;
__device__ __forceinline__ void x_send16_4(float* send, size_t at64, const float* v) {
    const unsigned long long w = (unsigned long long) pk_h2(v[0], v[1]) |
                                 ((unsigned long long) pk_h2(v[2], v[3]) << 32);
    ((unsigned long long*) send)[at64] = w;
}
__device__ __forceinline__ void x_recv16_4(float* recv, size_t at64, float* o) {
    volatile unsigned long long* q = (volatile unsigned long long*) ((unsigned long long*) recv + at64);
    unsigned long long w = q[0];
    const long long t0 = clock64();
    while ((unsigned) w == XNIL16 || (unsigned) (w >> 32) == XNIL16) {
        w = q[0];
        if (clock64() - t0 > 30000000000LL) {
            printf("mg: window f16 exchange waits too long\n");
            __trap();
        }
    }
    q[0] = ~0ull;
    const float2 a = __half22float2(as_h2((uint32_t) w));
    const float2 b = __half22float2(as_h2((uint32_t) (w >> 32)));
    o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y;
}
// int8 version of the window exchange: one f32 scale per 32 values (8 lanes), 4 bytes of data per thread
constexpr size_t X8_DATA = (size_t) XSLOTS * WMAXB * N / 2;   // 4-byte words: after the f16 area (bytes 0..212991)
constexpr size_t X8_SCALE = X8_DATA + (size_t) XSLOTS * WMAXB * (N / 4);
__device__ __forceinline__ unsigned pk_s16(float x) {
    if (!(x > 0.f)) return 0u;
    unsigned u = __float_as_uint(x);
    int e = (int) (u >> 23) - 96;
    unsigned m = (u & 0x7fffffu) + 0x1000u;
    if (m >= 0x800000u) { m = 0; ++e; }
    if (e <= 0) return 0u;
    if (e >= 63) return 0xffffu;
    return ((unsigned) e << 10) | (m >> 13);
}
__device__ __forceinline__ float up_s16(unsigned p) {
    if (p < 1024u) return 0.f;
    const unsigned u = (((p >> 10) + 96u) << 23) | ((p & 0x3ffu) << 13);
    return __uint_as_float(u);
}
__device__ __forceinline__ void x_send8_4(float* send, size_t at64, const float* v) {
    const unsigned lane = threadIdx.x & 31;
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    const float sc = m > 0.f ? m / 127.f : 0.f;
    unsigned w = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q = sc > 0.f ? __float2int_rn(v[k] / sc) : 0;
        q = max(-127, min(127, q));
        w |= ((unsigned) (q + 127)) << (8 * k);
    }
    ((unsigned*) send)[X8_DATA + at64] = w;
    const float sc_hi = __shfl_sync(0xffffffffu, sc, (int) (lane | 4u));
    if ((lane & 7) == 0) ((unsigned*) send)[X8_SCALE + (at64 >> 3)] = pk_s16(sc) | (pk_s16(sc_hi) << 16);
}
__device__ __forceinline__ void x_recv8_4(float* recv, size_t at64, float* o) {
    const unsigned lane = threadIdx.x & 31;
    volatile unsigned* qd = (volatile unsigned*) recv + X8_DATA + at64;
    unsigned w = qd[0];
    const long long t0 = clock64();
    while (w == XNIL16) {
        w = qd[0];
        if (clock64() - t0 > 30000000000LL) {
            printf("mg: window int8 exchange waits too long\n");
            __trap();
        }
    }
    qd[0] = ~0u;
    float sc = 0.f;
    if ((lane & 7) == 0) {
        volatile unsigned* qs = (volatile unsigned*) recv + X8_SCALE + (at64 >> 3);
        unsigned sw = qs[0];
        while (sw == XNIL16) {
            sw = qs[0];
            if (clock64() - t0 > 30000000000LL) {
                printf("mg: window int8 exchange scale waits too long\n");
                __trap();
            }
        }
        qs[0] = ~0u;
        sc = __uint_as_float(sw);
    }
    sc = __shfl_sync(0xffffffffu, sc, lane & ~7u);
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = (float) ((int) ((w >> (8 * k)) & 0xff) - 127) * sc;
}
__device__ __forceinline__ void x_recv8_sh(float* recv, size_t at64, float* o, float sc) {
    volatile unsigned* qd = (volatile unsigned*) recv + X8_DATA + at64;
    unsigned w = qd[0];
    const long long t0 = clock64();
    while (w == XNIL16) {
        w = qd[0];
        if (clock64() - t0 > 30000000000LL) { printf("mg: window int8 data waits too long\n"); __trap(); }
    }
    qd[0] = ~0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = (float) ((int) ((w >> (8 * k)) & 0xff) - 127) * sc;
}
// f16 version of k_joinp (default MG_XW=2): four floats a 64-bit store (two half2 words).
template <int NSEG, bool I8 = false>
__global__ void __launch_bounds__(1024) k_joinp16(const float* __restrict__ part, size_t ss, XchF X, unsigned k, int c,
                                                 float* __restrict__ x, const float* __restrict__ pw, const float* __restrict__ wn, LrX P) {
    constexpr int W = 4, J = 2;
    __shared__ float red[32];
    __shared__ __align__(16) float sx[N];
    __shared__ float ssc[I8 ? (N / 16) : 1];
    const int t = blockIdx.x, u = threadIdx.x;
    const size_t row = (size_t) t * N;
    const size_t slot = (size_t) (k % XSLOTS) * WMAXB * (N / 4) + (size_t) t * (N / 4);
    float v[J][W], sq = 0.f, p[NSEG][J][W];
#pragma unroll
    for (int s = 0; s < NSEG; ++s)
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const int i = W * (u + 1024 * j);
            if (i < N) {
                const float4 a = __ldg((const float4*) (part + (size_t) s * ss + row + i));
                p[s][j][0] = a.x; p[s][j][1] = a.y; p[s][j][2] = a.z; p[s][j][3] = a.w;
            } else {
                p[s][j][0] = p[s][j][1] = p[s][j][2] = p[s][j][3] = 0.f;
            }
        }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            float a = p[0][j][w];
#pragma unroll
            for (int s = 1; s < NSEG; ++s) a += p[s][j][w];
            v[j][w] = a;
        }
        if constexpr (I8) x_send8_4(X.send, slot + (size_t) i / 4, v[j]);
        else x_send16_4(X.send, slot + (size_t) i / 4, v[j]);
    }
    if constexpr (I8) {
        if (u < N / 32) {
            volatile unsigned* qs = (volatile unsigned*) X.recv + X8_SCALE + (size_t) ((k % XSLOTS) * WMAXB + t) * (N / 32) + u;
            unsigned sw = qs[0];
            const long long ts = clock64();
            while (sw == XNIL16) {
                sw = qs[0];
                if (clock64() - ts > 30000000000LL) { printf("mg: window int8 scale waits too long\n"); __trap(); }
            }
            qs[0] = ~0u;
            ssc[2 * u] = up_s16(sw & 0xffffu);
            ssc[2 * u + 1] = up_s16(sw >> 16);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
        float o[W];
        if constexpr (I8) x_recv8_sh(X.recv, slot + (size_t) i / 4, o, ssc[i >> 4]);
        else x_recv16_4(X.recv, slot + (size_t) i / 4, o);
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = c == 0 ? v[j][w] + o[w] : o[w] + v[j][w];
            sq = fmaf(v[j][w], v[j][w], sq);
        }
    }
    const float sc = rsqrtf(block_sum(sq, red) / N + EPS_POST);
    sq = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = x[row + i + w] + v[j][w] * sc * pw[i + w];
            sq = fmaf(v[j][w], v[j][w], sq);
        }
#pragma unroll
        for (int w = 0; w < W; ++w) x[row + i + w] = v[j][w];
    }
    const float sc2 = rsqrtf(block_sum(sq, red) / N + EPS);
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            const float a = v[j][w] * sc2 * wn[i + w];
            sx[i + w] = a;
            mx = fmaxf(mx, fabsf(a));
        }
    }
    mx = block_max(mx, red);
    const bool on = u < N / 8;
    const int base = 64 * (u >> 3) + 4 * (u & 7);
    float4 lo = make_float4(0.f, 0.f, 0.f, 0.f), hi = lo;
    if (on) lo = *(const float4*) (sx + base), hi = *(const float4*) (sx + base + 32);
    lr_store(P, t, NBN, u, on, lo, hi, mx);
}

// s = the two cards' partials (nseg column parts ss floats apart); x += rms(s, 1e-8) pw; the next product's vector rms(x) wn into P.
// Grid T blocks of 1024
template <int W, int NSEG>
__global__ void __launch_bounds__(1024) k_joinp(const float* __restrict__ part, size_t ss, XchF X, Xch XW, unsigned k, int c,
                                                float* __restrict__ x, const float* __restrict__ pw, const float* __restrict__ wn, LrX P) {
    constexpr int J = XM<W>::P;
    __shared__ float red[32];
    __shared__ __align__(16) float sx[N];
    const int t = blockIdx.x, u = threadIdx.x;
    const size_t row = (size_t) t * N, slot = W == 1 ? (size_t) (k % XSLOTS) * XW.slot + row : (size_t) (k % XSLOTS) * WMAXB * N + row;
    float v[J][W], sq = 0.f, p[NSEG][J][W];
    if (W == 2) {   // all parts' loads first
#pragma unroll
        for (int s = 0; s < NSEG; ++s)
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const int i = W * (u + 1024 * j);
                const float2 a = i < N ? __ldg((const float2*) (part + (size_t) s * ss + row + i)) : make_float2(0.f, 0.f);
                p[s][j][0] = a.x, p[s][j][W - 1] = a.y;
            }
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
#pragma unroll
        for (int w = 0; w < W; ++w) v[j][w] = 0.f;
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = W == 2 ? p[0][j][w] : part[row + i + w];
#pragma unroll
            for (int s = 1; s < NSEG; ++s) v[j][w] += W == 2 ? p[s][j][w] : part[(size_t) s * ss + row + i + w];
        }
        x_send<W>(X.send, XW.send, slot + i, v[j], k);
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
            sq = fmaf(v[j][w], v[j][w], sq);
        }
    }
    const float sc = rsqrtf(block_sum(sq, red) / N + EPS_POST);
    sq = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            v[j][w] = x[row + i + w] + v[j][w] * sc * pw[i + w];
            sq = fmaf(v[j][w], v[j][w], sq);
        }
#pragma unroll
        for (int w = 0; w < W; ++w) x[row + i + w] = v[j][w];
    }
    const float sc2 = rsqrtf(block_sum(sq, red) / N + EPS);
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = W * (u + 1024 * j);
        if (i >= N) continue;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            const float a = v[j][w] * sc2 * wn[i + w];
            sx[i + w] = a;
            mx = fmaxf(mx, fabsf(a));
        }
    }
    mx = block_max(mx, red);
    const bool on = u < N / 8;
    const int base = 64 * (u >> 3) + 4 * (u & 7);
    float4 lo = make_float4(0.f, 0.f, 0.f, 0.f), hi = lo;
    if (on) lo = *(const float4*) (sx + base), hi = *(const float4*) (sx + base + 32);
    lr_store(P, t, NBN, u, on, lo, hi, mx);
}
// k_argmax for T rows of n logits (grid T): out[2 t] = the largest, out[2 t + 1] = base + its index
__global__ void __launch_bounds__(1024) k_argmax_t(const float* __restrict__ l0, int n, int base, float* __restrict__ out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const float* l = l0 + (size_t) blockIdx.x * n;
    float v = -INFINITY;
    int idx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (l[i] > v) v = l[i], idx = i;
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
        if (v2 > v || (v2 == v && i2 < idx)) v = v2, idx = i2;
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) bv[w] = v, bi[w] = idx;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int) (blockDim.x >> 5); ++i)
            if (bv[i] > v || (bv[i] == v && bi[i] < idx)) v = bv[i], idx = bi[i];
        out[2 * blockIdx.x] = v;
        out[2 * blockIdx.x + 1] = __int_as_float(base + idx);
    }
}

// RoPE's cos/sin for the window's T positions: one block a token, the same arithmetic k_qkw did inline
__global__ void __launch_bounds__(HD) k_rope_tab(float* __restrict__ out, int pos0, float base) {
    const int t = threadIdx.x, tok = blockIdx.x;
    const float theta_scale = powf(base, -2.0f / HD);
    float theta = (float) (pos0 + tok);
    for (int i = 0; i < (t >> 1); ++i) theta *= theta_scale;
    out[(size_t) tok * 2 * HD + t] = cosf(theta);
    out[(size_t) tok * 2 * HD + HD + t] = sinf(theta);
}
// k_qk for windows: q | k | v | gate rows in nseg column parts ss floats apart; the sums, then k_qk's norms and RoPE; q and the gate
// go back in place (part 0). Grid (QHC + 1, T)
__global__ void __launch_bounds__(128) k_qkw(float* __restrict__ qkvg, int stride, const float* __restrict__ qw, const float* __restrict__ kw,
                                             int pos0, int rope, const float* __restrict__ rtab, void* __restrict__ Kc, void* __restrict__ Vc, int cap,
                                             size_t ss, int q8 = 0) {
    __shared__ float red[32], sv[HD];
    const int h = blockIdx.x, t = threadIdx.x, pos = pos0 + blockIdx.y;
    float* row = qkvg + (size_t) blockIdx.y * stride;
    auto pt = [&](int i) {
        float a[SG_QKV];
#pragma unroll
        for (int s = 0; s < SG_QKV; ++s) a[s] = row[(size_t) s * ss + i];
#pragma unroll
        for (int s = 1; s < SG_QKV; ++s) a[0] += a[s];
        return a[0];
    };
    const float own2 = pt(h < QHC ? QC + 2 * HD + h * HD + t : QC + HD + t);   // the gate, or V: loaded with the first
    const int o = h < QHC ? h * HD : QC;
    const float* w = h < QHC ? qw : kw;
    float val = pt(o + t);
    const float sc = rsqrtf(block_sum(val * val, red) / HD + EPS);
    val = val * sc * w[t];
    if (rope) {
        sv[t] = val;
        __syncthreads();
        const float* rb = rtab + (size_t) blockIdx.y * 2 * HD;
        const float cs = rb[t], sn = rb[HD + t];
        const float x0 = sv[t & ~1], x1 = sv[t | 1];
        val = (t & 1) ? x0 * sn + x1 * cs : x0 * cs - x1 * sn;
    }
    if (h == QHC) {
        const int cm = cap - 1;
        const int slot = (cap & cm) == 0 ? (pos & cm) : pos % cap;
        if (q8) {
            sv[t] = val;
            fwht128_s(sv, t);
            kvq_store((unsigned char*) Kc, slot, t, sv[t]);
            sv[t] = own2;
            fwht64x2_s(sv, t);
            kvq_store((unsigned char*) Vc, slot, t, sv[t]);
        } else {
            const size_t r = (size_t) slot * HD + t;
            ((__half*) Kc)[r] = __float2half(val);
            ((__half*) Vc)[r] = __float2half(own2);
        }
    } else {
        if (q8) {
            sv[t] = val;
            fwht128_s(sv, t);
            row[o + t] = sv[t];
        } else {
            row[o + t] = val;
        }
        row[QC + 2 * HD + h * HD + t] = own2;   // gate unrotated
    }
}

// ================================================================== 21 Dec: a sampled pick's candidates on the card (q4e_serve's
// Picker::pick(e, ..)): a logits row's k highest in the picker's order (value descending, the lower id first on equal values) as
// 64-bit keys (the value's bits made ordered) << 32 | ~id. A block sorts 2048 keys descending (bitonic) and keeps its first k;
// levels of blocks until one is left. Every key is exact (the value comes back bit for bit), so the host's merge of both cards'
// lists is the row's own top k
__device__ __forceinline__ uint32_t ord_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// x (n floats, ids base + i) or kin (n keys); out: k keys a block (descending)
__global__ void __launch_bounds__(1024) k_top_keys(const float* __restrict__ x, const unsigned long long* __restrict__ kin, int n,
                                                   int base, int k, unsigned long long* __restrict__ kout) {
    __shared__ unsigned long long s[2048];
    const int b0 = blockIdx.x * 2048;
    for (int j = threadIdx.x; j < 2048; j += 1024) {
        const int i = b0 + j;
        unsigned long long key = 0ull;
        if (i < n) key = x ? ((unsigned long long) ord_key(x[i]) << 32) | (unsigned long long) (~(uint32_t) (base + i)) : kin[i];
        s[j] = key;
    }
    __syncthreads();
    for (int size = 2; size <= 2048; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int t = threadIdx.x, i = 2 * t - (t & (stride - 1)), j = i + stride;
            const bool desc = (i & size) == 0;
            const unsigned long long a = s[i], b = s[j];
            if (desc ? a < b : a > b) s[i] = b, s[j] = a;
            __syncthreads();
        }
    for (int j = threadIdx.x; j < k; j += 1024) kout[(size_t) blockIdx.x * k + j] = s[j];
}
// out[i] = x[ids[i] - base] for the ids in [base, base + n), others untouched
__global__ void k_gather_row(const float* __restrict__ x, int base, int n, const int* __restrict__ ids, int m, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m && ids[i] >= base && ids[i] < base + n) out[i] = x[ids[i] - base];
}

}  // namespace mg
