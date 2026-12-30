// mg_win.cuh (21 Dec 2026): engine-mg's window product: T tokens (1..8, a token and its drafts) through a Q4_K matrix at once, bit for
// bit what k_mv16 gives each of them alone, so a reply is the same with and without drafts. k_mv16 is bound by reading the weights;
// here they are read once for all T tokens.
//   k_xprep: a token's x (STG 1: silu(gate) up) scaled by 2^S, rounded to f16 and laid out as k_mv16 stages it, with the 32-value sums
//            and 2^(24 - S): once a vector instead of once a block;
//   k_mw16:  a block takes WPB x RG x NR rows. The columns go by in tiles of 8 superblocks (a lane: one quarter of one superblock a
//            tile, as k_mv16's lanes), x's tile staged for all T tokens; a warp's RG rows x T tokens at once: the masks of a weight
//            word serve T tokens, a load of x serves RG rows. The same f16 chains of 8 products, the same f32 sums in the same order.
#pragma once
#include "mg_kern.cuh"

namespace mg {

struct XPrep {   // [T] prepared vectors of nb superblocks
    uint4* xh;    // [T][nb 32]: chunk c, word wi at 8 c + wi
    float* ss;    // [T][nb 8]
    float* un;    // [T]
};
template <int STG>
__global__ void __launch_bounds__(1024) k_xprep(const float* __restrict__ x0, int stride, int nb, XPrep P) {
    constexpr int NT = 1024, MAXU = (NBD * 32 + NT - 1) / NT;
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
            auto ld = [&](int i) {
                float4 v = __ldg((const float4*) (x + i));
                if (STG) {
                    const float4 g = v, uu = __ldg((const float4*) (x + n + i));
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
    const float sc = ldexpf(1.f, S);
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
            const int c = u >> 3, wi = u & 7;
            if (wi == 0) *(float2*) (P.ss + (size_t) t * nb * 8 + 2 * c) = make_float2(sl, sh);
            P.xh[(size_t) t * nu + u] = make_uint4(pk_h2(lo[k].x * sc, lo[k].z * sc), pk_h2(lo[k].y * sc, lo[k].w * sc),
                                                   pk_h2(hi[k].x * sc, hi[k].z * sc), pk_h2(hi[k].y * sc, hi[k].w * sc));
        }
    }
}
// lane 0's warp_sum of n <= 32 values v[0..n) at once: the same additions as warp_sum's tree for each (o = 16, 8, 4, 2, 1), but a
// shuffle serves two values. Value i ends in lane rev(i) order: returns this lane's value index's sum (index: bit k of the lane set
// takes the second of a pair at step k)
template <int NV>
__device__ __forceinline__ float warp_sum_many(const float (&v)[NV], int lane) {
    static_assert(NV == 32 || NV == 16 || NV == 8 || NV == 4 || NV == 2 || NV == 1, "a power of two");
    float a[NV];
#pragma unroll
    for (int i = 0; i < NV; ++i) a[i] = v[i];
    int o = 16;
#pragma unroll
    for (int n = NV; n > 1; n >>= 1, o >>= 1) {
        const bool up = lane & o;
#pragma unroll
        for (int i = 0; i < n / 2; ++i) {   // values i (kept by the lanes with bit o clear) and i + n / 2 (by the others)
            const float mine = up ? a[i + n / 2] : a[i], other = up ? a[i] : a[i + n / 2];
            a[i] = mine + __shfl_xor_sync(0xffffffffu, other, o);
        }
    }
    float r = a[0];
    for (; o; o >>= 1) r += __shfl_xor_sync(0xffffffffu, r, o);
    return r;
}
// the lane that holds value i of warp_sum_many<NV> (log2 NV halvings from bit 16 down)
template <int NV>
__device__ __forceinline__ int many_index(int lane) {   // the value this lane holds; it stores when its remaining low bits are 0
    int idx = 0, o = 16;
#pragma unroll
    for (int n = NV; n > 1; n >>= 1, o >>= 1)
        if (lane & o) idx += n / 2;
    return idx;
}
template <int WPB, int TT, int RG, int NR>
__global__ void __launch_bounds__(WPB * 32) k_mw16(const uint8_t* __restrict__ W, int nrows, int nb, const XPrep P, float* __restrict__ y,
                                                   int ldy) {
    constexpr int NT = WPB * 32, RW = RG * NR;
    __shared__ __align__(16) uint4 xs[TT * 288];
    __shared__ __align__(16) float s8[TT * 64];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane & 3;
    float un[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) un[t] = P.un[t];
    float a[RW * TT];
#pragma unroll
    for (int i = 0; i < RW * TT; ++i) a[i] = 0.f;
    const int r0 = (blockIdx.x * WPB + warp) * RW;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int left = min(8, nb - b0);
        for (int i = tid; i < TT * 256; i += NT) {
            const int t = i >> 8, j = i & 255;
            if (j < left * 32) xs[t * 288 + j + (j >> 3)] = __ldg(P.xh + (size_t) t * nb * 32 + b0 * 32 + j);
        }
        for (int i = tid; i < TT * 16; i += NT) {
            const int t = i >> 4, j = i & 15;
            if (j < left * 2) ((float4*) s8)[t * 16 + j] = __ldg((const float4*) (P.ss + (size_t) t * nb * 8 + b0 * 8) + j);
        }
        __syncthreads();
        const int bl = lane >> 2;
        if (bl < left) {
#pragma unroll
            for (int g = 0; g < NR; ++g) {
                uint32_t w[RG][8];
                float d[RG], dm[RG];
                int sc0[RG], m0[RG], sc1[RG], m1[RG];
#pragma unroll
                for (int r = 0; r < RG; ++r) {
                    const uint8_t* b = W + ((size_t) min(r0 + g * RG + r, nrows - 1) * nb + b0 + bl) * QB;
                    const uint4 hd = __ldg((const uint4*) b);
                    q4k_scales(hd, q, sc0[r], m0[r], sc1[r], m1[r]);
                    __half_raw h0, h1;
                    h0.x = (unsigned short) (hd.x & 0xFFFF);
                    h1.x = (unsigned short) (hd.x >> 16);
                    d[r] = __half2float(__half(h0)), dm[r] = __half2float(__half(h1));
                    *(uint4*) &w[r][0] = __ldg((const uint4*) (b + 16 + 32 * q));
                    *(uint4*) &w[r][4] = __ldg((const uint4*) (b + 32 + 32 * q));
                }
                half2 h[RG][TT][4];
#pragma unroll
                for (int r = 0; r < RG; ++r)
#pragma unroll
                    for (int t = 0; t < TT; ++t)
#pragma unroll
                        for (int k = 0; k < 4; ++k) h[r][t][k] = as_h2(0u);
                const int xc = 9 * (4 * bl + q);
#pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    uint4 xv[TT];
#pragma unroll
                    for (int t = 0; t < TT; ++t) xv[t] = xs[t * 288 + xc + wi];
#pragma unroll
                    for (int r = 0; r < RG; ++r) {
                        const uint32_t v = w[r][wi];
                        const half2 v0 = as_h2(v & 0x000F000Fu), v1 = as_h2((v >> 8) & 0x000F000Fu), v2 = as_h2((v >> 4) & 0x000F000Fu),
                                    v3 = as_h2((v >> 12) & 0x000F000Fu);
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
                for (int r = 0; r < RG; ++r)
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        const float2 f0 = __half22float2(__hadd2(h[r][t][0], h[r][t][1])), f1 = __half22float2(__hadd2(h[r][t][2], h[r][t][3]));
                        const float A0 = (f0.x + f0.y) * un[t], A1 = (f1.x + f1.y) * un[t];
                        const float2 sv = *(const float2*) (s8 + t * 64 + 8 * bl + 2 * q);
                        a[(g * RG + r) * TT + t] += d[r] * (sc0[r] * A0 + sc1[r] * A1) - dm[r] * (m0[r] * sv.x + m1[r] * sv.y);
                    }
            }
        }
        __syncthreads();
    }
    constexpr int NV = RW * TT;
    if constexpr (NV <= 32 && (NV & (NV - 1)) == 0) {
        const float s = warp_sum_many<NV>(a, lane);
        const int i = many_index<NV>(lane), row = r0 + i / TT;
        if ((lane & (32 / NV - 1)) == 0 && row < nrows) y[(size_t) (i % TT) * ldy + row] = s;
    } else {
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const float s = warp_sum(a[i]);
            const int row = r0 + i / TT;
            if (lane == 0 && row < nrows) y[(size_t) (i % TT) * ldy + row] = s;
        }
    }
}

}  // namespace mg
