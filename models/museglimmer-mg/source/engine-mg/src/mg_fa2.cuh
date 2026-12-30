// mg_fa2.cuh (22 Dec 2026): k_fa with fewer instructions beside the products (a tile of 32 positions: 2048 HFMA2 of ~3900 instructions
// there). The same sums of the same products; the last bits differ from k_fa's (3,635 tokens: another check sum, the same next token). What goes: the ring's division every tile (a
// running remainder), the register copies of partly unrolled loops, the masks of tiles that lie wholly inside every token's reach, and the
// rescaling of the sums where no row found a new largest score (times 1).
// TB: tokens a block (4: 4 tokens x 16 heads, as k_fa; 16: 16 tokens x 4 heads, so a warp's 16 rows are ONE head's). A weight under 2^-25 is
// 0 in f16; a warp whose 16 rows x 32 positions are all 0 has nothing to add and skips its P V (the same bits: 0 v changes no sum).
// The grid is ceil(T / 4) (TB 4) or (ceil(T / 16), 4) (TB 16). A window's tiles start at the block's first token's window: TB 16 gives other
// last bits there; the global layers' start at 0. ST 1: count the tiles and the skipped ones (g_fast)
// FS 1: a dot's two f16 halves added and converted by one HADD2.F32. EX 1: exp2 of scores staged in log2 units (2 instructions, not ~8)
#pragma once
#include "mg_kern.cuh"
namespace mg {
static __device__ unsigned long long g_fast[4];   // warp tiles, all-zero ones, weights, zero weights
template <int FS, int EX, int TB = 4, int SK = 1, int ST = 0, int KVF16 = 0>
__global__ void __launch_bounds__(FT) k_fa2(const float* __restrict__ qkvg, int stride, int T, const void* __restrict__ Kc,
                                            const void* __restrict__ Vc, int cap, int pos0, int window, float scale,
                                            __half* __restrict__ o16, int q8) {
    __shared__ __align__(16) uint32_t Qs[FQ * QSTR];
    __shared__ __align__(16) uint32_t KV[FP * KSTR];
    __shared__ __align__(16) __half Ps[FP * PSTR];   // [position][row]
    const int tid = threadIdx.x, rg = tid >> 3, cg = tid & 7;
    const int t0 = blockIdx.x * TB, nq = min(TB, T - t0), hg = TB == 16 ? (int) blockIdx.y * 4 : 0;
    // row r of the block: its token and head
    auto tok = [&](int r) { return TB == 16 ? r & 15 : r >> 4; };
    auto head = [&](int r) { return TB == 16 ? hg + (r >> 4) : r & 15; };
    const float qsc = EX ? scale * 1.44269504f : scale;
    for (int i = tid; i < FQ * 64; i += FT) {   // Q (scaled) as f16 pairs
        const int r = i >> 6, dp = i & 63, tq = tok(r), h = head(r);
        float a = 0.f, b = 0.f;
        if (tq < nq) {
            const float* q = qkvg + (size_t) (t0 + tq) * stride + h * HD + 2 * dp;
            a = q[0] * qsc, b = q[1] * qsc;
        }
        Qs[r * QSTR + dp] = h2_bits(a, b);
    }
    const int tq = TB == 16 ? (4 * rg) & 15 : rg >> 2, pt = pos0 + t0 + tq;   // this thread's first token (TB 4: its and its warp's only one)
    // the tiles every row of the warp reads whole: from the last token's window to the first token's position
    const int tz = TB == 16 ? 15 : tq, flo = window > 0 ? max(0, pos0 + t0 + tz - window + 1) : 0, fhi = pos0 + t0 + (TB == 16 ? 0 : tq);
    const bool warpok = tz < nq;
    const int posb = pos0 + t0 + nq - 1, lo = window > 0 ? max(0, pos0 + t0 - window + 1) : 0;
    float O[4][16], m[4], l[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        m[i] = -INFINITY, l[i] = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) O[i][k] = 0.f;
    }
    uint4 pre[4];
    const unsigned char* Kq = (const unsigned char*) Kc;
    const unsigned char* Vq = (const unsigned char*) Vc;
    // a tile's 32 rows x 16 uint4, 4 a thread: rows (tid >> 4) + 8 j. tm: the tile's first position in the ring; last: the tile's rows
    // 0 .. last exist (V: zeros behind, their weights are 0)
    auto fetch = [&](const unsigned char* src, int tm, int last) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = (tid >> 4) + 8 * j, x = tm + row;
            const unsigned idx = min((unsigned) (x - cap), (unsigned) x);
            pre[j] = row > last ? make_uint4(0u, 0u, 0u, 0u)
                                : (KVF16 || !q8) ? __ldg((const uint4*) ((const __half*) src + (size_t) idx * HD + 8 * (tid & 15)))
                                                 : kvq_load8(src, (int) idx, 8 * (tid & 15));
        }
    };
    auto store = [&](bool turn) {   // turn (K): components y z w x, see k_fa
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 v = pre[j];
            *(uint4*) &KV[(tid >> 4) * KSTR + 4 * (tid & 15) + 8 * KSTR * j] = turn ? make_uint4(v.y, v.z, v.w, v.x) : v;
        }
    };
    int tm = lo % cap;
    if (lo <= posb) fetch(Kq, tm, FP);
    for (int tb = lo; tb <= posb; tb += FP) {
        __syncthreads();   // the last tile's P V is done with KV (and Q is staged)
        store(true);
        __syncthreads();
        fetch(Vq, tm, posb - tb);   // V rows in flight during the scores
        float s[4][4];
        {
            half2 ha[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) s[i][j] = 0.f, ha[i][j] = __float2half2_rn(0.f);
            const uint32_t *q0 = Qs + 4 * rg * QSTR, *k0 = KV + cg * KSTR;
#pragma unroll
            for (int d8 = 0; d8 < 16; ++d8) {
                uint4 qv[4], kv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = *(const uint4*) (q0 + i * QSTR + 4 * d8);
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = *(const uint4*) (k0 + 8 * j * KSTR + 4 * d8);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        half2 a = ha[i][j];
                        a = __hfma2(as_h2(qv[i].x), as_h2(kv[j].w), a);
                        a = __hfma2(as_h2(qv[i].y), as_h2(kv[j].x), a);
                        a = __hfma2(as_h2(qv[i].z), as_h2(kv[j].y), a);
                        a = __hfma2(as_h2(qv[i].w), as_h2(kv[j].z), a);
                        ha[i][j] = a;
                    }
                if ((d8 & 7) == 7) {   // every 64 dims to f32
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if constexpr (FS) {
                                s[i][j] += __half2float(__hadd(__low2half(ha[i][j]), __high2half(ha[i][j])));
                            } else {
                                const float2 f = __half22float2(ha[i][j]);
                                s[i][j] += f.x + f.y;
                            }
                            ha[i][j] = __float2half2_rn(0.f);
                        }
                }
            }
        }
        // the online softmax: a row's 32 columns sit in the 8 lanes cg = 0..7 of its row group
        if (!(warpok && tb >= flo && tb + FP - 1 <= fhi)) {   // (the same for the whole warp)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int pi = TB == 16 ? pt + i : pt, li = window > 0 ? pi - window + 1 : 0;
                const bool rok = (TB == 16 ? tq + i : tq) < nq;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int p = tb + cg + 8 * j;
                    s[i][j] = rok && p <= pi && p >= li ? s[i][j] : -INFINITY;
                }
            }
        }
        float mn[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float mx = fmaxf(fmaxf(s[i][0], s[i][1]), fmaxf(s[i][2], s[i][3]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mn[i] = fmaxf(m[i], mx);
        }
        if (__any_sync(0xffffffffu, mn[0] != m[0] || mn[1] != m[1] || mn[2] != m[2] || mn[3] != m[3])) {   // a new largest score in the warp
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float corr = m[i] == -INFINITY ? 0.f : EX ? exp2f(m[i] - mn[i]) : expf(m[i] - mn[i]);
                l[i] *= corr;
                m[i] = mn[i];
#pragma unroll
                for (int k = 0; k < 16; ++k) O[i][k] *= corr;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = s[i][j] - m[i];   // a row without any score: m = -inf (k_fa: weights 0)
                const float e = m[i] == -INFINITY ? 0.f : EX ? exp2f(x) : expf(x);
                s[i][j] = e;
                sum += e;
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 4);
            l[i] += sum;
        }
        uint32_t any = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {   // P as [position][row]: the 4 rows of this thread in one 8-byte store
            const uint2 w = make_uint2(h2_bits(s[0][j], s[1][j]), h2_bits(s[2][j], s[3][j]));
            *(uint2*) &Ps[cg * PSTR + 4 * rg + 8 * PSTR * j] = w;
            any |= w.x | w.y;
            if (ST) {
                int z = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) z += __float2half(s[i][j]) == __float2half(0.f);
                atomicAdd(&g_fast[2], 4ull), atomicAdd(&g_fast[3], (unsigned long long) z);
            }
        }
        const bool some = !SK || __any_sync(0xffffffffu, any != 0);
        if (ST && (tid & 31) == 0) atomicAdd(&g_fast[0], 1ull), atomicAdd(&g_fast[1], (unsigned long long) !some);
        __syncthreads();   // the scores are done with K; P is visible
        store(false);      // V
        __syncthreads();
        tm += FP;
        if (tm >= cap) tm -= cap;
        if (tb + FP <= posb) fetch(Kq, tm, FP);   // the next K rows in flight during P V
        if (some) {
            half2 pa[4][8];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int k = 0; k < 8; ++k) pa[i][k] = __float2half2_rn(0.f);
            const __half* p0 = Ps + 4 * rg;
            const uint32_t* v00 = KV + 4 * cg;
#pragma unroll
            for (int p = 0; p < FP; ++p) {
                const uint2 pw = *(const uint2*) (p0 + p * PSTR);
                const uint4 v0 = *(const uint4*) (v00 + p * KSTR), v1 = *(const uint4*) (v00 + p * KSTR + 32);
                const half2 p01 = as_h2(pw.x), p23 = as_h2(pw.y);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const half2 w = i < 2 ? p01 : p23, pr = (i & 1) ? __high2half2(w) : __low2half2(w);
                    pa[i][0] = __hfma2(pr, as_h2(v0.x), pa[i][0]);
                    pa[i][1] = __hfma2(pr, as_h2(v0.y), pa[i][1]);
                    pa[i][2] = __hfma2(pr, as_h2(v0.z), pa[i][2]);
                    pa[i][3] = __hfma2(pr, as_h2(v0.w), pa[i][3]);
                    pa[i][4] = __hfma2(pr, as_h2(v1.x), pa[i][4]);
                    pa[i][5] = __hfma2(pr, as_h2(v1.y), pa[i][5]);
                    pa[i][6] = __hfma2(pr, as_h2(v1.z), pa[i][6]);
                    pa[i][7] = __hfma2(pr, as_h2(v1.w), pa[i][7]);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float2 f = __half22float2(pa[i][k]);
                    O[i][2 * k] += f.x, O[i][2 * k + 1] += f.y;
                }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int h = head(4 * rg + i), tr = tok(4 * rg + i);
        if (tr >= nq) continue;
        const float inv = 1.f / l[i];
        __half* o = o16 + (size_t) (t0 + tr) * QC + h * HD;
        const float* g = qkvg + (size_t) (t0 + tr) * stride + QC + 2 * HD + h * HD;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = k < 4 ? 8 * cg + 2 * k : 64 + 8 * cg + 2 * (k - 4);
            const float a = q8 ? O[i][2 * k] * inv : O[i][2 * k] * inv / (1.f + expf(-g[d]));
            const float b = q8 ? O[i][2 * k + 1] * inv : O[i][2 * k + 1] * inv / (1.f + expf(-g[d + 1]));
            *(uint32_t*) (o + d) = h2_bits(a, b);
        }
    }
}
// 32-query-row (2 heads x 16 tokens) block for the global f16-read attention: 128 threads,
// 2 rows per thread, 4 keys per thread; shared 21,760 B -> 3 blocks/SM. Same per-row
// arithmetic order as k_fa2<0,0,16,1,0,0,1>, so the same bits. window == 0 only.
template <int SK = 1>
__global__ void __launch_bounds__(128, 3) k_fa2_h2(const float* __restrict__ qkvg, int stride, int T, const void* __restrict__ Kc,
                                                   const void* __restrict__ Vc, int cap, int pos0, float scale,
                                                   __half* __restrict__ o16, int q8) {
    __shared__ __align__(16) uint32_t Qs[32 * QSTR];
    __shared__ __align__(16) uint32_t KV[FP * KSTR];
    __shared__ __align__(16) __half Ps[FP * PSTR];
    const int tid = threadIdx.x, rg = tid >> 3, cg = tid & 7;
    const int t0 = (int) blockIdx.x * 16, nq = min(16, T - t0), hg = (int) blockIdx.y * 2;
    auto tok = [&](int r) { return r & 15; };
    auto head = [&](int r) { return hg + (r >> 4); };
    for (int i = tid; i < 32 * 64; i += 128) {
        const int r = i >> 6, dp = i & 63, tq = tok(r), h = head(r);
        float a = 0.f, b = 0.f;
        if (tq < nq) {
            const float* q = qkvg + (size_t) (t0 + tq) * stride + h * HD + 2 * dp;
            a = q[0] * scale, b = q[1] * scale;
        }
        Qs[r * QSTR + dp] = h2_bits(a, b);
    }
    const int r0 = 2 * rg, tc0 = r0 & 15, tc1 = tc0 + 1;
    const int posb = pos0 + t0 + nq - 1;
    float O[2][16], m[2], l[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        m[i] = -INFINITY, l[i] = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) O[i][k] = 0.f;
    }
    uint4 pre[4];
    const unsigned char* Kq = (const unsigned char*) Kc;
    const unsigned char* Vq = (const unsigned char*) Vc;
    auto fetch = [&](const unsigned char* src, int tm, int last) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = (tid >> 4) + 8 * j, x = tm + row;
            const unsigned idx = min((unsigned) (x - cap), (unsigned) x);
            pre[j] = row > last ? make_uint4(0u, 0u, 0u, 0u)
                                : __ldg((const uint4*) ((const __half*) src + (size_t) idx * HD + 8 * (tid & 15)));
        }
    };
    auto store = [&](bool turn) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 v = pre[j];
            *(uint4*) &KV[(tid >> 4) * KSTR + 4 * (tid & 15) + 8 * KSTR * j] = turn ? make_uint4(v.y, v.z, v.w, v.x) : v;
        }
    };
    int tm = 0;
    if (posb >= 0) fetch(Kq, tm, FP);
    for (int tb = 0; tb <= posb; tb += FP) {
        __syncthreads();
        store(true);
        __syncthreads();
        fetch(Vq, tm, posb - tb);
        float s[2][4];
        {
            half2 ha[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) s[i][j] = 0.f, ha[i][j] = __float2half2_rn(0.f);
            const uint32_t *q0 = Qs + 2 * rg * QSTR, *k0 = KV + cg * KSTR;
#pragma unroll
            for (int d8 = 0; d8 < 16; ++d8) {
                uint4 qv[2], kv[4];
#pragma unroll
                for (int i = 0; i < 2; ++i) qv[i] = *(const uint4*) (q0 + i * QSTR + 4 * d8);
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = *(const uint4*) (k0 + 8 * j * KSTR + 4 * d8);
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        half2 a = ha[i][j];
                        a = __hfma2(as_h2(qv[i].x), as_h2(kv[j].w), a);
                        a = __hfma2(as_h2(qv[i].y), as_h2(kv[j].x), a);
                        a = __hfma2(as_h2(qv[i].z), as_h2(kv[j].y), a);
                        a = __hfma2(as_h2(qv[i].w), as_h2(kv[j].z), a);
                        ha[i][j] = a;
                    }
                if ((d8 & 7) == 7) {
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 f = __half22float2(ha[i][j]);
                            s[i][j] += f.x + f.y;
                            ha[i][j] = __float2half2_rn(0.f);
                        }
                }
            }
        }
        const bool ok = tc1 < nq && tb + FP - 1 <= pos0 + t0 + tc0;
        if (!__all_sync(0xffffffffu, ok)) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int tq = i ? tc1 : tc0;
                const int pi = pos0 + t0 + tq;
                const bool rok = tq < nq;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int p = tb + cg + 8 * j;
                    s[i][j] = rok && p <= pi ? s[i][j] : -INFINITY;
                }
            }
        }
        float mn[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float mx = fmaxf(fmaxf(s[i][0], s[i][1]), fmaxf(s[i][2], s[i][3]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mn[i] = fmaxf(m[i], mx);
        }
        if (__any_sync(0xffffffffu, mn[0] != m[0] || mn[1] != m[1])) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float corr = m[i] == -INFINITY ? 0.f : expf(m[i] - mn[i]);
                l[i] *= corr;
                m[i] = mn[i];
#pragma unroll
                for (int k = 0; k < 16; ++k) O[i][k] *= corr;
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = s[i][j] - m[i];
                const float e = m[i] == -INFINITY ? 0.f : expf(x);
                s[i][j] = e;
                sum += e;
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 4);
            l[i] += sum;
        }
        uint32_t any = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t w = h2_bits(s[0][j], s[1][j]);
            *(uint32_t*) &Ps[(cg + 8 * j) * PSTR + 2 * rg] = w;
            any |= w;
        }
        const bool some = !SK || __any_sync(0xffffffffu, any != 0);
        __syncthreads();
        store(false);
        __syncthreads();
        tm += FP;
        if (tm >= cap) tm -= cap;
        if (tb + FP <= posb) fetch(Kq, tm, FP);
        if (some) {
            half2 pa[2][8];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int k = 0; k < 8; ++k) pa[i][k] = __float2half2_rn(0.f);
            const __half* p0 = Ps + 2 * rg;
            const uint32_t* v00 = KV + 4 * cg;
#pragma unroll
            for (int p = 0; p < FP; ++p) {
                const half2 pw = *(const half2*) (p0 + p * PSTR);
                const uint4 v0 = *(const uint4*) (v00 + p * KSTR), v1 = *(const uint4*) (v00 + p * KSTR + 32);
                const half2 pr0 = __low2half2(pw), pr1 = __high2half2(pw);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const half2 pr = i ? pr1 : pr0;
                    pa[i][0] = __hfma2(pr, as_h2(v0.x), pa[i][0]);
                    pa[i][1] = __hfma2(pr, as_h2(v0.y), pa[i][1]);
                    pa[i][2] = __hfma2(pr, as_h2(v0.z), pa[i][2]);
                    pa[i][3] = __hfma2(pr, as_h2(v0.w), pa[i][3]);
                    pa[i][4] = __hfma2(pr, as_h2(v1.x), pa[i][4]);
                    pa[i][5] = __hfma2(pr, as_h2(v1.y), pa[i][5]);
                    pa[i][6] = __hfma2(pr, as_h2(v1.z), pa[i][6]);
                    pa[i][7] = __hfma2(pr, as_h2(v1.w), pa[i][7]);
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float2 f = __half22float2(pa[i][k]);
                    O[i][2 * k] += f.x, O[i][2 * k + 1] += f.y;
                }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = r0 + i, h = head(r), tr = tok(r);
        if (tr >= nq) continue;
        const float inv = 1.f / l[i];
        __half* o = o16 + (size_t) (t0 + tr) * QC + h * HD;
        const float* g = qkvg + (size_t) (t0 + tr) * stride + QC + 2 * HD + h * HD;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = k < 4 ? 8 * cg + 2 * k : 64 + 8 * cg + 2 * (k - 4);
            const float a = q8 ? O[i][2 * k] * inv : O[i][2 * k] * inv / (1.f + expf(-g[d]));
            const float b = q8 ? O[i][2 * k + 1] * inv : O[i][2 * k + 1] * inv / (1.f + expf(-g[d + 1]));
            *(uint32_t*) (o + d) = h2_bits(a, b);
        }
    }
}
// inverse H64 of a card's attention output (two segments) and the unrotated gate; grid (T, QHC)
__global__ void __launch_bounds__(HD) k_fwht64_gate_o16(__half* o16, const float* qkvg, int stride, int T) {
    __shared__ float s[HD];
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __half* o = o16 + (size_t) t * QC + h * HD;
    s[d] = __half2float(o[d]);
    fwht64x2_s(s, d);
    const float g = qkvg[(size_t) t * stride + QC + 2 * HD + h * HD + d];
    o[d] = __float2half(s[d] / (1.f + expf(-g)));
}
// reading's attention of T tokens, by MG_FA: 1 k_fa, 2 k_fa2, 3 k_fa2 with blocks of one head on the global layers too (2 and 3 give each
// other's bits), 4 as 3 with FS 1 and EX 1 (no faster), 8 / 9: 2 / 3 counting (fa_report)
inline void fa_launch(int mode, const float* qkvg, int stride, int T, const void* K, const void* V, int cap, int pos0, int window, float scale, __half* o16, int q8, cudaStream_t st) {
    const dim3 g4((T + 3) / 4), g16((T + 15) / 16, 4);
#define FA(...) k_fa2<__VA_ARGS__>
    const bool gl = window == 0;
    auto finish = [&]() { if (q8) k_fwht64_gate_o16<<<dim3(T, QHC), HD, 0, st>>>(o16, qkvg, stride, T); };
    if (mode <= 1) k_fa<<<g4, FT, 0, st>>>(qkvg, stride, T, (const __half*) K, (const __half*) V, cap, pos0, window, scale, o16);
    else if (mode == 8 || (mode == 9 && !gl)) { FA(0, 0, 4, 1, 1)<<<g4, FT, 0, st>>>(qkvg, stride, T, K, V, cap, pos0, window, scale, o16, q8); finish(); }
    else if (mode == 9) { FA(0, 0, 16, 1, 1)<<<g16, FT, 0, st>>>(qkvg, stride, T, K, V, cap, pos0, window, scale, o16, q8); finish(); }
    else if (mode == 4 && gl) { FA(1, 1, 16)<<<g16, FT, 0, st>>>(qkvg, stride, T, K, V, cap, pos0, window, scale, o16, q8); finish(); }
    else if (mode == 4) { FA(1, 1, 4)<<<g4, FT, 0, st>>>(qkvg, stride, T, K, V, cap, pos0, window, scale, o16, q8); finish(); }
    else if (mode == 3 && gl) { FA(0, 0, 16)<<<g16, FT, 0, st>>>(qkvg, stride, T, K, V, cap, pos0, window, scale, o16, q8); finish(); }
    else { FA(0, 0, 4)<<<g4, FT, 0, st>>>(qkvg, stride, T, K, V, cap, pos0, window, scale, o16, q8); finish(); }
#undef FA
}
// q8 global K/V (FWHT-rotated, int8 + 4 f16 scales a row) to f16 rows for the f16-read attention path (same bits as kvq_load8)
__global__ void __launch_bounds__(256) k_kvq16(const void* __restrict__ Kc, const void* __restrict__ Vc,
                                               __half* __restrict__ K16, __half* __restrict__ V16, int rows) {
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4), d0 = 8 * (threadIdx.x & 15);
    if (row >= rows) return;
    *(uint4*) (K16 + (size_t) row * HD + d0) = kvq_load8((const unsigned char*) Kc, row, d0);
    *(uint4*) (V16 + (size_t) row * HD + d0) = kvq_load8((const unsigned char*) Vc, row, d0);
}
// reading's attention of T tokens from f16 rows of the global layers' K/V (same bits as the q8 fetch: k_kvq16 wrote what kvq_load8 reads)
inline void fa_launch16(const float* qkvg, int stride, int T, const void* K, const void* V, int cap, int pos0, int window,
                        float scale, __half* o16, int q8, cudaStream_t st) {
    const dim3 g16((T + 15) / 16, 4);
    k_fa2<0, 0, 16, 1, 0, 1><<<g16, FT, 0, st>>>(qkvg, stride, T, K, V, cap, pos0, window, scale, o16, q8);
    if (q8) k_fwht64_gate_o16<<<dim3(T, QHC), HD, 0, st>>>(o16, qkvg, stride, T);
}
// 32-row (2-head) f16-read blocks for the global layers, n = 256 or 512 halves (3 blocks/SM)
inline void fa_launch16_h2(const float* qkvg, int stride, int T, const void* K, const void* V, int cap, int pos0, float scale,
                           __half* o16, int q8, cudaStream_t st) {
    const dim3 g((T + 15) / 16, 8);
    k_fa2_h2<1><<<g, 128, 0, st>>>(qkvg, stride, T, K, V, cap, pos0, scale, o16, q8);
    if (q8) k_fwht64_gate_o16<<<dim3(T, QHC), HD, 0, st>>>(o16, qkvg, stride, T);
}
// MG_FA=8 / 9: how much of the attention's P V had nothing but zero weights
inline void fa_report() {
    for (int c = 0; c < NC; ++c) {
        unsigned long long v[4] = {};
        CK(cudaSetDevice(c));
        CK(cudaMemcpyFromSymbol(v, g_fast, sizeof(v)));
        if (v[0]) std::fprintf(stderr, "mg: card %d: %.1f M warp tiles, %.1f %% all zero; weights %.1f %% zero\n", c, v[0] * 1e-6, 100. * v[1] / v[0], 100. * v[3] / v[2]);
        const unsigned long long z[4] = {};
        CK(cudaMemcpyToSymbol(g_fast, z, sizeof(z)));
    }
}
}  // namespace mg
