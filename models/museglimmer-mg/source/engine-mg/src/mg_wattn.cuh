// mg_wattn.cuh (21 Dec 2026): a window's attention. k_attn_part takes every token and position in f32 by itself; here a block takes all of
// the window's tokens (TT, rounded up to 1, 2, 4, 8) x HPB heads = NQ queries over tiles of 128 positions: a K or V row is read once for all of
// them, Q K^T and P V are f16 products (as reading's k_fa: f16 sums of 64 dims / 32 positions, then f32), q and the weights come from
// shared memory as broadcasts (one load for a warp). The tiles lie at absolute positions and every sum has a fixed order, so a token's bits
// do not depend on the window it is in. Writes the splits k_attn_comb joins: part + ((t S + z) 16 + h) 130 = m, l, acc[128].
#pragma once
#include "mg_lr.cuh"

namespace mg {

constexpr int WT = 128;   // positions a tile = threads a block
// the largest of NV values a lane over the warp's lanes: value i's ends in the lanes with many_index<NV>(lane) == i
template <int NV>
__device__ __forceinline__ float warp_max_many(const float (&v)[NV], int lane) {
    float a[NV];
#pragma unroll
    for (int i = 0; i < NV; ++i) a[i] = v[i];
    int o = 16;
#pragma unroll
    for (int n = NV; n > 1; n >>= 1, o >>= 1) {
        const bool up = lane & o;
#pragma unroll
        for (int i = 0; i < n / 2; ++i) {
            const float mine = up ? a[i + n / 2] : a[i], other = up ? a[i] : a[i + n / 2];
            a[i] = fmaxf(mine, __shfl_xor_sync(0xffffffffu, other, o));
        }
    }
    float r = a[0];
    for (; o; o >>= 1) r = fmaxf(r, __shfl_xor_sync(0xffffffffu, r, o));
    return r;
}
// tokens t0 .. t0 + T - 1 of the window at pos0; split z: tiles [(zb + z) G, (zb + z + 1) G). Grid (16 / HPB head groups, S)
// DR (the drafter): four KV heads a position (a KV head serves 4 query heads), no causal mask, nothing below floor0
// KM: 0 = f16 rows (row-major), 1 = q8_0 rows, 2 = decode f16 cache (K tiled [tile][dim chunk][128 pos][8 halfs], V row-major)
template <int TT, int HPB, bool DR = false, int KM = 0>   // HPB heads a block
__global__ void __launch_bounds__(WT) k_wattn(const float* __restrict__ qkvg, int stride, int t0, int T, const void* __restrict__ Kc,
                                              const void* __restrict__ Vc, int cap, int pos0, int window, int zb, int G, int S, float scale,
                                              float* __restrict__ part, int floor0 = 0) {
    constexpr bool Q8 = KM == 1;
    constexpr bool KT = KM == 2;
    constexpr int NQ = TT * HPB;
    static_assert(NQ % 4 == 0 && NQ <= 32 && (NQ & (NQ - 1)) == 0, "queries: 4, 8, 16 or 32");
    __shared__ __align__(16) uint4 qs[16 * NQ];          // [8 dims][query]: 4 half2
    __shared__ __align__(16) __half ps[WT * ((NQ + 7) / 8 * 8)];   // [position][query]
    __shared__ __align__(16) float ws[4 * ((NQ + 3) / 4 * 4)];     // a warp's max / sum of every query
    __shared__ __align__(8) float2 ac[NQ * 64];
    constexpr int PQ = (NQ + 7) / 8 * 8, WQ = (NQ + 3) / 4 * 4;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, h0 = blockIdx.x * HPB, z = blockIdx.y;
    const int first = pos0 + t0, last = first + T - 1;
    constexpr int KR = DR ? 4 * HD : HD;   // halves a position (drafter only)
    const __half* Kh = (const __half*) Kc;
    const __half* Vh = (const __half*) Vc;
    if constexpr (DR) { Kh += (h0 >> 2) * HD; Vh += (h0 >> 2) * HD; }
    const unsigned char* Kq = (const unsigned char*) Kc;
    const unsigned char* Vq = (const unsigned char*) Vc;
    const int pa = (zb + z) * G * WT, lo = max(pa, max(floor0, window > 0 ? first - window + 1 : 0)), hi = min(last, pa + G * WT - 1);
    const bool pow2 = (cap & (cap - 1)) == 0;
    const int cmask = cap - 1;
    float m[NQ], l[NQ];
#pragma unroll
    for (int j = 0; j < NQ; ++j) m[j] = -INFINITY, l[j] = 0.f;
    float2 acc[NQ];
#pragma unroll
    for (int j = 0; j < NQ; ++j) acc[j] = make_float2(0.f, 0.f);
    if (lo <= hi) {
        for (int i = tid; i < 16 * NQ; i += WT) {
            const int j = i % NQ, c8 = i / NQ, t = j / HPB, h = h0 + j % HPB;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t < T) {
                const float* q = qkvg + (size_t) (t0 + t) * stride + h * HD + 8 * c8;
                const float4 a = *(const float4*) q, b = *(const float4*) (q + 4);
                v = make_uint4(pk_h2(a.x * scale, a.y * scale), pk_h2(a.z * scale, a.w * scale), pk_h2(b.x * scale, b.y * scale), pk_h2(b.z * scale, b.w * scale));
            }
            qs[i] = make_uint4(v.y, v.z, v.w, v.x);   // a quarter turn (the register banks, as in k_fa)
        }
        __syncthreads();
        for (int tb = lo / WT * WT; tb <= hi; tb += WT) {
            // PRE (up to 2 tokens: registers to spare): the tile's K row and V columns are all in flight before anything waits for one
            constexpr bool PRE = TT <= 2 && !Q8 && !KT;
            half2 vp[PRE ? 64 : 1];
            uint4 kp[PRE ? 16 : 1];
            if (PRE) {
                const int q = tb + tid, iv = (tid >> 6) * 64;
                const int kq = q >= lo && q <= hi ? q : lo;
                const int kqi = pow2 ? (kq & cmask) : (kq % cap);
                const uint4* kr = (const uint4*) (Kh + (size_t) kqi * KR);
#pragma unroll
                for (int c = 0; c < (PRE ? 16 : 1); ++c) kp[c] = __ldg(kr + c);
                const int pb = tb + iv;
                int vr = pow2 ? (pb & cmask) : (pb % cap);
#pragma unroll
                for (int i = 0; i < (PRE ? 64 : 1); ++i) {
                    const int pp = pb + i;
                    vp[i] = pp >= lo && pp <= hi ? as_h2(__ldg((const unsigned*) (Vh + (size_t) vr * KR + 2 * (tid & 63)))) : as_h2(0u);
                    vr = vr + 1 == cap ? 0 : vr + 1;
                }
            }
            const int p = tb + tid;
            const bool full = tb >= lo && tb + WT - 1 <= hi;
            float s[NQ];
            {   // scores: a thread one position
                half2 a[NQ];
#pragma unroll
                for (int j = 0; j < NQ; ++j) s[j] = 0.f;
                const bool on = p >= lo && p <= hi;
                const int kbase = on ? p : lo;
                const int kslot = pow2 ? (kbase & cmask) : (kbase % cap);
                const uint4* kr = (const uint4*) (Kh + (size_t) kslot * KR);
                const unsigned char* krow = Kq + (size_t) kslot * KVQ_ROW;
                const int ktile = kslot >> 7, kpos = kslot & 127;
                const uint4* Kt = (const uint4*) Kh;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
#pragma unroll
                    for (int j = 0; j < NQ; ++j) a[j] = as_h2(0u);
                    uint4 k[8];
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        if constexpr (Q8) k[c] = kvq_load8(krow, 0, (half * 8 + c) * 8);
                        else if constexpr (KT) k[c] = Kt[((size_t) ktile * 16 + (half * 8 + c)) * 128 + kpos];
                        else k[c] = PRE ? kp[PRE ? half * 8 + c : 0] : __ldg(kr + half * 8 + c);
                    }
#pragma unroll
                    for (int c = 0; c < 8; ++c)
#pragma unroll
                        for (int j = 0; j < NQ; ++j) {
                            const uint4 q = qs[(half * 8 + c) * NQ + j];
                            a[j] = __hfma2(as_h2(q.w), as_h2(k[c].x), a[j]);
                            a[j] = __hfma2(as_h2(q.x), as_h2(k[c].y), a[j]);
                            a[j] = __hfma2(as_h2(q.y), as_h2(k[c].z), a[j]);
                            a[j] = __hfma2(as_h2(q.z), as_h2(k[c].w), a[j]);
                        }
#pragma unroll
                    for (int j = 0; j < NQ; ++j) {
                        const float2 f = __half22float2(a[j]);
                        s[j] += f.x + f.y;
                    }
                }
#pragma unroll
                for (int j = 0; j < NQ; ++j) {
                    const int pt = first + j / HPB;
                    if (!(on && j / HPB < T && (DR || p <= pt) && (window <= 0 || p > pt - window))) s[j] = -INFINITY;
                }
            }
            // the online softmax: every query's max over the block, then its sum
            float mn[NQ];
            {
                const float r = warp_max_many<NQ>(s, lane);
                if ((lane & (32 / NQ - 1)) == 0) ws[warp * WQ + many_index<NQ>(lane)] = r;
                __syncthreads();
#pragma unroll
                for (int j = 0; j < NQ; j += 4) {
                    float4 a = *(const float4*) (ws + j);
#pragma unroll
                    for (int w = 1; w < 4; ++w) {
                        const float4 b = *(const float4*) (ws + w * WQ + j);
                        a = make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
                    }
                    mn[j] = fmaxf(m[j], a.x), mn[j + 1] = fmaxf(m[j + 1], a.y), mn[j + 2] = fmaxf(m[j + 2], a.z), mn[j + 3] = fmaxf(m[j + 3], a.w);
                }
            }
#pragma unroll
            for (int j = 0; j < NQ; ++j) s[j] = s[j] == -INFINITY ? 0.f : __expf(s[j] - mn[j]);
            __syncthreads();
            {
                const float r = warp_sum_many<NQ>(s, lane);
                if ((lane & (32 / NQ - 1)) == 0) ws[warp * WQ + many_index<NQ>(lane)] = r;
            }
#pragma unroll
            for (int j = 0; j < NQ; j += 4) *(uint2*) (ps + tid * PQ + j) = make_uint2(pk_h2(s[j], s[j + 1]), pk_h2(s[j + 2], s[j + 3]));
            __syncthreads();
#pragma unroll
            for (int j = 0; j < NQ; j += 4) {
                float4 a = *(const float4*) (ws + j);
#pragma unroll
                for (int w = 1; w < 4; ++w) a = f4add(a, *(const float4*) (ws + w * WQ + j));
                const float sm[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float c = m[j + u] == -INFINITY ? 0.f : __expf(m[j + u] - mn[j + u]);
                    l[j + u] = l[j + u] * c + sm[u];
                    m[j + u] = mn[j + u];
                    acc[j + u].x *= c, acc[j + u].y *= c;
                }
            }
            // values: a thread two dims over half of the tile's positions
            const int d = 2 * (tid & 63), i0 = (tid >> 6) * 64;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                half2 a[NQ];
#pragma unroll
                for (int j = 0; j < NQ; ++j) a[j] = as_h2(0u);
                const int vb = tb + i0 + half * 32;
                if (full) {
                    auto vstep = [&](int ip, int pp, int vpmod, int i) {
                        half2 v;
                        if constexpr (Q8) v = as_h2(kvq_load2(Vq, vpmod, d));
                        else if constexpr (KT) v = *(const half2*) (Vh + (size_t) vpmod * HD + d);
                        else v = PRE ? vp[PRE ? half * 32 + i : 0] : *(const half2*) (Vh + (size_t) vpmod * KR + d);
#pragma unroll
                        for (int j = 0; j < NQ; j += 4) {
                            const uint2 w = *(const uint2*) (ps + ip * PQ + j);
                            const half2 w0 = as_h2(w.x), w1 = as_h2(w.y);
                            a[j] = __hfma2(__low2half2(w0), v, a[j]);
                            a[j + 1] = __hfma2(__high2half2(w0), v, a[j + 1]);
                            a[j + 2] = __hfma2(__low2half2(w1), v, a[j + 2]);
                            a[j + 3] = __hfma2(__high2half2(w1), v, a[j + 3]);
                        }
                    };
                    if constexpr (NQ == 16) {
                        int vp = pow2 ? (vb & cmask) : (vb % cap);
#pragma unroll
                        for (int i = 0; i < 32; ++i) {
                            vstep(i0 + half * 32 + i, tb + i0 + half * 32 + i, vp, i);
                            vp = vp + 1 == cap ? 0 : vp + 1;
                        }
                    } else {
                        int vp = pow2 ? (vb & cmask) : (vb % cap);
#pragma unroll 8
                        for (int i = 0; i < 32; ++i) {
                            vstep(i0 + half * 32 + i, tb + i0 + half * 32 + i, vp, i);
                            vp = vp + 1 == cap ? 0 : vp + 1;
                        }
                    }
                } else {
                    auto vstep = [&](int ip, int pp, int vpmod, int i) {
                        half2 v;
                        if constexpr (Q8) v = pp >= lo && pp <= hi ? as_h2(kvq_load2(Vq, vpmod, d)) : as_h2(0u);
                        else if constexpr (KT) v = pp >= lo && pp <= hi ? *(const half2*) (Vh + (size_t) vpmod * HD + d) : as_h2(0u);
                        else v = PRE ? vp[PRE ? half * 32 + i : 0] : pp >= lo && pp <= hi ? *(const half2*) (Vh + (size_t) vpmod * KR + d) : as_h2(0u);
#pragma unroll
                        for (int j = 0; j < NQ; j += 4) {
                            const uint2 w = *(const uint2*) (ps + ip * PQ + j);
                            const half2 w0 = as_h2(w.x), w1 = as_h2(w.y);
                            a[j] = __hfma2(__low2half2(w0), v, a[j]);
                            a[j + 1] = __hfma2(__high2half2(w0), v, a[j + 1]);
                            a[j + 2] = __hfma2(__low2half2(w1), v, a[j + 2]);
                            a[j + 3] = __hfma2(__high2half2(w1), v, a[j + 3]);
                        }
                    };
                    if constexpr (NQ == 16) {
                        int vp = pow2 ? (vb & cmask) : (vb % cap);
#pragma unroll
                        for (int i = 0; i < 32; ++i) {
                            vstep(i0 + half * 32 + i, tb + i0 + half * 32 + i, vp, i);
                            vp = vp + 1 == cap ? 0 : vp + 1;
                        }
                    } else {
                        int vp = pow2 ? (vb & cmask) : (vb % cap);
#pragma unroll 8
                        for (int i = 0; i < 32; ++i) {
                            vstep(i0 + half * 32 + i, tb + i0 + half * 32 + i, vp, i);
                            vp = vp + 1 == cap ? 0 : vp + 1;
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NQ; ++j) {
                    const float2 f = __half22float2(a[j]);
                    acc[j].x += f.x, acc[j].y += f.y;
                }
            }
            __syncthreads();
        }
    }
    if (tid >= 64)
#pragma unroll
        for (int j = 0; j < NQ; ++j) ac[j * 64 + (tid & 63)] = acc[j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        const int t = j / HPB;
        if (t >= T) break;
        float* o = part + ((size_t) ((t0 + t) * S + z) * QHC + h0 + j % HPB) * APART;
        if (tid == 0) *(float2*) o = make_float2(m[j], l[j]);
        if (tid < 64) {
            const float2 b = ac[j * 64 + tid];
            *(float2*) (o + 2 + 2 * tid) = make_float2(acc[j].x + b.x, acc[j].y + b.y);
        }
    }
}

// Fill the decode f16 cache for global layers from the q8 K/V rows [lo, hi): K tiled [tile][dim chunk][128 pos][8 halfs], V row-major.
// Same bits as kvq_load8/kvq_load2; the cache lives in the idle kv16 prefill scratch.
__global__ void __launch_bounds__(256) k_kvcache(const void* __restrict__ Kc, const void* __restrict__ Vc,
                                                 __half* __restrict__ Kt, __half* __restrict__ Vt, int lo, int hi) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int row = lo + (idx >> 4), c = idx & 15;
    if (row >= hi) return;
    const uint4 kv = kvq_load8((const unsigned char*) Kc, row, c * 8);
    const uint4 vv = kvq_load8((const unsigned char*) Vc, row, c * 8);
    const int tile = row >> 7, pos = row & 127;
    ((uint4*) Kt)[((size_t) tile * 16 + c) * 128 + pos] = kv;
    ((uint4*) Vt)[(size_t) row * 16 + c] = vv;
}

}  // namespace mg
