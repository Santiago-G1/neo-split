// Project Neo: k_gemmL, k_gemmN (gemmn.cuh) with slice-owned weight staging (SOLO_GN_L). Included after gemmn.cuh.
//
// k_gemmN's staging threads fetch 16 values of their row per stage, so the words of a 64-value slice (and its scales)
// are requested again for every 16 values, and the 32-byte sectors around them for every stage. Here a staging thread
// owns a whole 64-value slice of its row for a window of 128 k: it loads the slice's words once into registers and
// decodes 32 values in each of the two stages that use it. Threads 0-127 own the window's first slice, 128-255 the second.
// All loads of a window are issued together one stage ahead, outside any branch.
// Arithmetic: the same decoded values, fp16 partial sums, flush periods and fp32 additions in the same order as k_gemmN
// (bit-identical outputs).
#pragma once

namespace solo {

template <int T> __host__ __device__ constexpr bool gl_type() {
    return T == T_I3L || T == T_I3L8 || T == T_Q5L || T == T_Q4L || T == T_Q6L || T == T_I4L || T == T_IQ2_XXS ||
           T == T_IQ3_XXS || T == T_Q8L || d2_type<T>();
}
// D2L types: compact tables instead of the 4 bytes per 4 grid values of the IQ2 grids (IQ2_S: 8 KB, which leaves room for
// one stage buffer only). The IQ2 grids hold 8, 25 and 43 only: g2 = 2 bits per value, ex = fp16 values of 4 codes,
// sx = fp16 sign bits of 4 values.
template <int T> __host__ __device__ constexpr bool gl_g2() { return T == T_2XXL || T == T_2XSL || T == T_2SL; }
template <int T> __host__ __device__ constexpr int gl_tab_words() {
    return d2_type<T>() ? (gl_g2<T>() ? qtab_grid_words<T>() / 4 + 512 : qtab_grid_words<T>()) + 32 + (T == T_2SL ? 0 : 32)
                        : qtab_words<T>() > 0 ? qtab_words<T>() : 1;
}
struct GlTab {
    const uint16_t* g2;
    const uint2 *ex, *sx;
    const uint32_t* g;
    const uint8_t* ks;
};
template <int T>
__device__ __forceinline__ GlTab gl_tab_load(uint32_t* sm) {
    GlTab tb;
    constexpr int N = qtab_grid_words<T>() / 2, GW = gl_g2<T>() ? N / 2 + 512 : 2 * N;
    const int tid = threadIdx.x;
    if constexpr (gl_g2<T>()) {
        const uint2* src = (const uint2*)qtab_grid_src<T>();
        for (int i = tid; i < N; i += blockDim.x) {
            const uint2 v = __ldg(src + i);
            uint32_t a = (v.x >> 4) & 0x03030303u, b = (v.y >> 4) & 0x03030303u;  // 8, 25, 43 -> 0, 1, 2
            a = (a | (a >> 6) | (a >> 12) | (a >> 18)) & 255;
            b = (b | (b >> 6) | (b >> 12) | (b >> 18)) & 255;
            ((uint16_t*)sm)[i] = (uint16_t)(a | (b << 8));
        }
        auto f = [](int c) { return c == 0 ? 0x4800u : c == 1 ? 0x4E40u : 0x5160u; };  // fp16 8, 25, 43
        if (tid < 256)
            ((uint2*)(sm + N / 2))[tid] = make_uint2(f(tid & 3) | (f((tid >> 2) & 3) << 16), f((tid >> 4) & 3) | (f(tid >> 6) << 16));
    } else {
        for (int i = tid; i < 2 * N; i += blockDim.x) sm[i] = __ldg(qtab_grid_src<T>() + i);
    }
    if (tid < 16)
        ((uint2*)(sm + GW))[tid] = make_uint2(((tid & 1) << 15) | ((uint32_t)(tid & 2) << 30), ((tid & 4) << 13) | ((uint32_t)(tid & 8) << 28));
    if constexpr (T != T_2SL)
        if (tid < 128) ((uint8_t*)(sm + GW + 32))[tid] = ksigns_iq2xs[tid];
    tb.g2 = (const uint16_t*)sm;
    tb.ex = (const uint2*)(sm + N / 2);
    tb.g = sm;
    tb.sx = (const uint2*)(sm + GW);
    tb.ks = (const uint8_t*)(sm + GW + 32);
    return tb;
}
template <int T>
__device__ __forceinline__ uint4 gl_group(const D2Raw& r, int t, const GlTab& tb) {
    const uint32_t ix = d2_idx<T>(r, t);
    uint32_t s = d2_sgn<T>(r, t);
    if constexpr (T != T_2SL) s = tb.ks[s];
    if constexpr (gl_g2<T>()) {
        const uint32_t c = tb.g2[ix];
        const uint2 a = tb.ex[c & 255], b = tb.ex[c >> 8], x = tb.sx[s & 15], y = tb.sx[s >> 4];
        return make_uint4(a.x ^ x.x, a.y ^ x.y, b.x ^ y.x, b.y ^ y.y);
    } else {
        return gn_grid8(tb.g[ix & 255], tb.g[ix >> 8], s);
    }
}
struct GlRaw {
    uint32_t w[17];
};
// all words of slice i (64 values) of a row; no arithmetic on loaded values here (it would wait for them)
template <int T>
__device__ __forceinline__ void gl_load(const uint8_t* __restrict__ row, int i, GlRaw& r) {
    if constexpr (d2_type<T>()) {
        D2Raw s;
        d2_load<T, false>(row, i, s);
#pragma unroll
        for (int j = 0; j < d2_words<T>(); ++j) r.w[j] = s.w[j];
        if constexpr (T == T_2XSL) r.w[6] = s.sc;
        r.w[7] = s.d;
    } else if constexpr (T == T_I3L || T == T_I3L8) {
        constexpr int L = T == T_I3L ? 32 : 8;
        const int l = i % L;
        const uint8_t* base = row + (i / L) * (55 * L / 2);
        const uint32_t* wv = (const uint32_t*)base;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.w[j] = __ldg(wv + j * L + l);
        r.w[4] = __ldg((const uint16_t*)(base + 24 * L) + l);
        r.w[5] = __ldg(wv + 4 * L + l);
        r.w[6] = __ldg(wv + 5 * L + l);
        r.w[7] = __ldg(base + 26 * L + l);
        r.w[8] = __ldg((const uint16_t*)(base + 27 * L) + l / 4);
    } else if constexpr (T == T_Q5L || T == T_Q4L || T == T_Q6L || T == T_I4L) {
        const int l = i & 31;
        const uint8_t* base = row + (i >> 5) * ls_chunk_bytes<T>();
        constexpr int NW = T == T_Q5L ? 10 : T == T_Q6L ? 12 : 8;
#pragma unroll
        for (int j = 0; j < NW; ++j) r.w[j] = ls_wldg<T>(base, l, j);
        if constexpr (T == T_Q4L || T == T_Q5L) {
            const uint32_t* dbase = (const uint32_t*)(base + ls_dreg_off<T>());
            const uint4 dv = __ldg((const uint4*)(dbase + (l & ~3)));
            r.w[NW] = dv.x, r.w[NW + 1] = dv.y, r.w[NW + 2] = dv.z, r.w[NW + 3] = dv.w;
            r.w[NW + 4] = __ldg(dbase + l);
        } else if constexpr (T == T_Q6L) {
            r.w[12] = ls_wldg<T>(base, l, 12);
            r.w[13] = __ldg((const uint16_t*)(base + 13 * 128) + l / 4);
        } else {
            const uint16_t* aux = (const uint16_t*)(base + 8 * 128);
            const uint2 a4 = __ldg((const uint2*)(aux + (l & ~3)));
            r.w[8] = __ldg(aux + l);
            r.w[9] = a4.x, r.w[10] = a4.y;
        }
    } else if constexpr (T == T_Q8L) {  // 256 quants, then one fp16 scale per 32
        const uint8_t* b = row + (i >> 2) * 272;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 x = __ldg((const uint4*)(b + 64 * (i & 3)) + j);
            r.w[4 * j] = x.x, r.w[4 * j + 1] = x.y, r.w[4 * j + 2] = x.z, r.w[4 * j + 3] = x.w;
        }
        r.w[16] = __ldg((const uint32_t*)(b + 256) + (i & 3));
    } else if constexpr (T == T_IQ2_XXS) {
        const block_iq2_xxs* x = (const block_iq2_xxs*)row + (i >> 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) r.w[j] = __ldg(x->qs + 8 * (i & 3) + j);
        r.w[8] = __ldg((const uint16_t*)&x->d);
    } else if constexpr (T == T_IQ3_XXS) {
        const block_iq3_xxs* x = (const block_iq3_xxs*)row + (i >> 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) r.w[j] = __ldg((const uint16_t*)(x->qs + 16 * (i & 3)) + j);
#pragma unroll
        for (int j = 0; j < 4; ++j) r.w[8 + j] = __ldg((const uint16_t*)(x->qs + QK_K / 4) + 4 * (i & 3) + j);
        r.w[12] = __ldg((const uint16_t*)&x->d);
    }
}
// the GnRaw of dql for values 16 q .. 16 q + 15 of the slice (q a constant after unrolling)
template <int T>
__device__ __forceinline__ GnRaw gl_unit(const GlRaw& r, int q) {
    GnRaw g;
    if constexpr (T == T_I3L || T == T_I3L8) {
        g.a = r.w[q], g.b = r.w[q + 1], g.c = r.w[q < 2 ? 5 : 6], g.d = r.w[7], g.e = r.w[8];
    } else if constexpr (T == T_Q5L || T == T_Q4L) {
        constexpr int NW = T == T_Q5L ? 10 : 8;
        if constexpr (T == T_Q5L) {
            const int w0 = (5 * q) >> 1;
            g.a = r.w[w0], g.b = r.w[w0 + 1], g.c = r.w[w0 + 2];
        } else {
            g.a = r.w[2 * q], g.b = r.w[2 * q + 1];
        }
        g.d = r.w[NW + 4], g.e = r.w[NW], g.f = r.w[NW + 1], g.g = r.w[NW + 2], g.h = r.w[NW + 3];
    } else if constexpr (T == T_Q6L) {
        g.a = r.w[3 * q], g.b = r.w[3 * q + 1], g.c = r.w[3 * q + 2], g.d = r.w[12], g.e = r.w[13];
    } else if constexpr (T == T_I4L) {
        g.a = r.w[2 * q], g.b = r.w[2 * q + 1], g.c = r.w[8], g.e = r.w[9], g.f = r.w[10];
    } else if constexpr (T == T_Q8L) {
        g.a = r.w[4 * q], g.b = r.w[4 * q + 1], g.c = r.w[4 * q + 2], g.d = r.w[4 * q + 3], g.e = r.w[16] >> (16 * (q >> 1));
    } else if constexpr (T == T_IQ2_XXS) {
        const int o = 4 * (q >> 1);
        g.a = r.w[o] | (r.w[o + 1] << 16), g.b = r.w[o + 2] | (r.w[o + 3] << 16), g.c = r.w[8];
    } else if constexpr (T == T_IQ3_XXS) {
        const int o = 8 + 2 * (q >> 1);
        g.a = r.w[2 * q] | (r.w[2 * q + 1] << 16), g.b = r.w[o] | (r.w[o + 1] << 16), g.c = r.w[12];
    }
    return g;
}

// One 8-k step (4 k pairs) of the register tile. The activations are loaded 4 k at a time: with 8 tokens per thread the
// 8-k loads of gn_step cost 32 registers and the kernel spills.
template <bool FIRST, int RTE, int RME, int RM, int RT, int NTX, int NTY, int SP>
__device__ __forceinline__ void gl_step(const __half (*__restrict__ Wb)[SP], const __half (*__restrict__ Xb)[SP], int kk,
                                        int ty, int tx, half2 (&ah)[RM][RT]) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint2 xq[RTE];
#pragma unroll
        for (int j = 0; j < RTE; ++j) xq[j] = *(const uint2*)&Xb[tx + NTX * j][kk + 4 * h];
#pragma unroll
        for (int i = 0; i < RME; ++i) {
            const uint2 wq = *(const uint2*)&Wb[ty + NTY * i][kk + 4 * h];
#pragma unroll
            for (int p = 0; p < 2; ++p)
#pragma unroll
                for (int j = 0; j < RTE; ++j) {
                    const uint32_t wu = p ? wq.y : wq.x, xu = p ? xq[j].y : xq[j].x;
                    const half2 w = *(const half2*)&wu, x = *(const half2*)&xu;
                    ah[i][j] = (FIRST && h == 0 && p == 0) ? __hmul2(w, x) : __hfma2(w, x, ah[i][j]);
                }
        }
    }
}

// BM = 128 rows, stages of 32 k. BT = 32: 4x4 register tiles, 256 threads, 2 blocks per SM. BT = 64: 4x4, 512 threads
// (weights staged by threads 0-255, activations by 256-511). BT = 128 (dense matrices): 8x8 register tiles, 256 threads
// with up to 255 registers, one block per SM; the decoded weights serve twice the tokens.
// The fp32 accumulators are kept in units of the activation scale of the current 256-value block (a power of two) and
// rescaled at the window boundaries: the same roundings as adding d 2^-s (lo + hi), without the product per output.
template <int T, int BT>
__global__ void __launch_bounds__(BT == 64 ? 512 : 256, BT == 32 ? 2 : 1) k_gemmL(const uint8_t* __restrict__ W, size_t rb, size_t eb,
                                                int K, int M, const __half* __restrict__ Xh,
                                                const float* __restrict__ sinv, const float* __restrict__ xs16,
                                                const int* __restrict__ xrow, float* __restrict__ Y, int ldy,
                                                const int* __restrict__ yrow, const GTile* __restrict__ tiles,
                                                const int* __restrict__ ntiles, int mode, float* __restrict__ part,
                                                size_t pstride, int swapxy) {
    constexpr int NTH = BT == 64 ? 512 : 256, BM = 128, BK = 32, SP = BK + 8, RM = BT == 128 ? 8 : 4, RT = RM, NTX = BT / RT, NTY = BM / RM, XU = 4;
    constexpr bool MIN = gh_min<T>(), SPLIT = BT == 64;
    constexpr int XN = BT * XU > 256 ? 2 : 1;  // 8-value activation units per staging thread
    static_assert(NTX * NTY == NTH, "thread count");
    constexpr int FL = gn_flush<T>();
    const int tix = swapxy ? blockIdx.x : blockIdx.y;
    if (tix >= *ntiles) return;
    const GTile tl = tiles[tix];
    const int m0 = (swapxy ? blockIdx.y : blockIdx.x) * BM;
    __shared__ __align__(16) __half Ws[2][BM][SP];
    __shared__ __align__(16) __half Xs[2][BT][SP];
    __shared__ float Ds[2][2][BM];
    __shared__ float Ms[MIN ? 2 : 1][MIN ? BM : 1];
    __shared__ float Ss[2][BT], Xm[MIN ? 2 : 1][MIN ? BT : 1];
    __shared__ int xr[BT];
    __shared__ __align__(16) uint32_t tabs[gl_tab_words<T>()];
    QTab tb;
    GlTab tg;
    if constexpr (d2_type<T>()) tg = gl_tab_load<T>(tabs);
    else tb = qtab_load<T>(tabs);
    const int tid = threadIdx.x;
    __shared__ uint32_t i4t[T == T_I4L ? 256 : 1];
    if constexpr (T == T_I4L)
        if (tid < 256) i4t[tid] = gn_pair(kvalues_iq4nl[tid & 15], kvalues_iq4nl[tid >> 4]);
    if (tid < BT) {
        const int i = tl.start + tid;
        xr[tid] = tid < tl.cnt ? (xrow ? xrow[i] : i) : -1;
    }
    const int tx = tid % NTX, ty = tid / NTX;
    half2 ah[RM][RT];
    float acc[RM][RT];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RT; ++j) {
            acc[i][j] = 0.f;
            ah[i][j] = __float2half2_rn(0.f);
        }
    __syncthreads();
    const bool isw = !SPLIT || tid < 256;
    const int wrow = tid % BM, own = (tid / BM) & 1;  // the slice of the 128-k window this thread stages
    const bool wok = m0 + wrow < M;
    constexpr bool MW = BT == 32;  // rows past M masked instead of branched over (faster for the expert tiles only)
    const uint32_t wmask = wok ? 0xffffffffu : 0u;
    const uint8_t* wr = W + (size_t)tl.e * eb + (size_t)(wok ? m0 + wrow : 0) * rb;
    const int xt = SPLIT ? (tid & 255) : tid;
    const bool xact = SPLIT ? tid >= 256 : tid < BT * XU / XN;
    const int xtok = xact ? xt * XN / XU : 0, xp = xt * XN % XU;
    const int xrr = xact ? xr[xtok] : -1;
    const __half* xsl = Xh + (size_t)(xrr >= 0 ? xrr : 0) * K + xp * 8;
    const float* sil = sinv + (size_t)(xrr >= 0 ? xrr : 0) * (K / 256);
    const float* sml = xs16 + (size_t)(xrr >= 0 ? xrr : 0) * (K / 16);
    uint4 xv[XN];
    float xsi = 0.f, xsm = 0.f, xsm1 = 0.f;
    GlRaw raw;
    auto wload = [&](int kw) {
        if (isw) gl_load<T>(wr, kw / 64 + own, raw);
    };
    auto xload = [&](int k0) {
#pragma unroll
        for (int u = 0; u < XN; ++u) xv[u] = *(const uint4*)(xsl + k0 + 8 * u);
        xsi = sil[k0 / 256];
        if constexpr (MIN) xsm = sml[k0 / 16], xsm1 = sml[k0 / 16 + 1];
    };
    // decode and store stage PHN (0-3) of the window in raw, into buffer b
    auto put = [&](int PHN, int b) {
        if (isw && own == (PHN >> 1)) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int q = 2 * (PHN & 1) + h;
                uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
                float d = 0.f, m = 0.f;
                if constexpr (d2_type<T>()) {
                    if (MW || wok) {
                        D2Raw s;
#pragma unroll
                        for (int j = 0; j < d2_words<T>(); ++j) s.w[j] = raw.w[j];
                        s.sc = T == T_2XSL ? raw.w[6] : 0u;
                        s.d = raw.w[7];
                        d = d2_scale<T>(s, q);
                        v0 = gl_group<T>(s, 2 * q, tg);
                        v1 = gl_group<T>(s, 2 * q + 1, tg);
                    }
                } else if (MW || wok) {
                    dqd<T>(wr, 16 * q, gl_unit<T>(raw, q), v0, v1, d, m, tb, i4t);
                }
                if constexpr (MW) {
                    v0.x &= wmask, v0.y &= wmask, v0.z &= wmask, v0.w &= wmask;
                    v1.x &= wmask, v1.y &= wmask, v1.z &= wmask, v1.w &= wmask;
                }
                *(uint4*)&Ws[b][wrow][16 * h] = v0;
                *(uint4*)&Ws[b][wrow][16 * h + 8] = v1;
                Ds[b][h][wrow] = d;
                if constexpr (MIN)
                    if (h == 0) Ms[b][wrow] = m;
            }
        }
        if (xact) {
#pragma unroll
            for (int u = 0; u < XN; ++u) *(uint4*)&Xs[b][xtok][8 * (xp + u)] = xrr >= 0 ? xv[u] : make_uint4(0, 0, 0, 0);
            {  // the threads of a token hold the same values
                Ss[b][xtok] = xrr >= 0 ? xsi : 1.f;
                if constexpr (MIN) Xm[b][xtok] = xrr >= 0 ? xsm + xsm1 : 0.f;
            }
        }
    };
    const int kb = (int)((long)K / 128 * blockIdx.z / gridDim.z) * 128, ke = (int)((long)K / 128 * (blockIdx.z + 1) / gridDim.z) * 128;
    wload(kb);
    xload(kb);
    put(0, 0);
    __syncthreads();
    int sb[RT];  // bits of the scale the accumulators of column j are in
#pragma unroll
    for (int j = 0; j < RT; ++j) sb[j] = 0x3f800000;
    // RTE token columns and RME row groups computed (the others hold no tokens / no rows of the matrix)
    auto loop = [&](auto rte, auto rme) {
        constexpr int RTE = decltype(rte)::value, RME = decltype(rme)::value;
        for (int kw = kb; kw < ke; kw += 128) {
            const bool last = kw + 128 >= ke;
#pragma unroll
            for (int PH = 0; PH < 4; ++PH) {
                const int b = PH & 1, kn = PH == 3 && last ? kb : kw + 32 * PH + 32;
                if (PH == 3) wload(kn);
                xload(kn);
                if (PH == 0)  // unconditional: inside a 256-value block the factor is 1
#pragma unroll
                    for (int j = 0; j < RTE; ++j) {
                        const int nb = __float_as_int(Ss[b][tx + NTX * j]);
                        const float f = __int_as_float(sb[j] - nb + 0x3f800000);  // old scale / new scale, both powers of two
                        sb[j] = nb;
#pragma unroll
                        for (int i = 0; i < RME; ++i) acc[i][j] *= f;
                    }
                auto step = [&](auto gc) {  // explicit calls: the compiler does not unroll this as a loop
                    constexpr int g = decltype(gc)::value;
                    gl_step<g == 0 || (FL == 16 && g == 2), RTE, RME, RM, RT, NTX, NTY, SP>(Ws[b], Xs[b], 8 * g, ty, tx, ah);
                    if constexpr ((FL == 16 && g == 1) || g == 3) {
#pragma unroll
                        for (int i = 0; i < RME; ++i) {
                            const float dr = Ds[b][g / 2][ty + NTY * i];
#pragma unroll
                            for (int j = 0; j < RTE; ++j)
                                acc[i][j] = fmaf(dr, __low2float(ah[i][j]) + __high2float(ah[i][j]), acc[i][j]);
                        }
                    }
                };
                step(std::integral_constant<int, 0>{});
                step(std::integral_constant<int, 1>{});
                step(std::integral_constant<int, 2>{});
                step(std::integral_constant<int, 3>{});
                if constexpr (MIN) {
#pragma unroll
                    for (int i = 0; i < RME; ++i) {
                        const float mr = Ms[b][ty + NTY * i];
#pragma unroll
                        for (int j = 0; j < RTE; ++j) acc[i][j] = fmaf(-mr, Xm[b][tx + NTX * j], acc[i][j]);
                    }
                }
                put((PH + 1) & 3, b ^ 1);
                __syncthreads();
            }
        }
    };
    if constexpr (BT == 128) {
        using R = std::integral_constant<int, RM>;
        if (T == T_Q8L && M - m0 <= NTY) loop(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});  // hc down_inject: 260 rows
        else if (tl.cnt <= 4 * NTX) loop(std::integral_constant<int, 4>{}, R{});
        else if (tl.cnt <= 6 * NTX) loop(std::integral_constant<int, 6>{}, R{});
        else loop(std::integral_constant<int, 8>{}, R{});
    } else {
        using R = std::integral_constant<int, RM>;
        if (tl.cnt <= 2 * NTX) loop(std::integral_constant<int, 2>{}, R{});
        else if (tl.cnt <= 3 * NTX) loop(std::integral_constant<int, 3>{}, R{});
        else loop(std::integral_constant<int, 4>{}, R{});
    }
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int i = 0; i < RM; ++i) acc[i][j] *= __int_as_float(sb[j]);
    // outputs through the stage buffers, as k_gemmN
    constexpr int SROW = BM + 1, CT = 32;
    static_assert((2 * BM * SP / 2) / SROW >= CT, "output staging");
    float* S = (float*)&Ws[0][0][0];
    float* dst = gridDim.z > 1 ? part + (size_t)blockIdx.z * pstride : Y;
    const bool add = mode && gridDim.z == 1;
#pragma unroll
    for (int c = 0; c < BT / CT; ++c) {
#pragma unroll
        for (int j = 0; j < RT; ++j) {
            const int tok = tx + NTX * j - c * CT;
            if (tok >= 0 && tok < CT)
#pragma unroll
                for (int i = 0; i < RM; ++i) S[tok * SROW + ty + NTY * i] = acc[i][j];
        }
        __syncthreads();
        for (int idx = tid; idx < CT * BM; idx += NTH) {
            const int tk = c * CT + idx / BM, r = idx % BM;
            if (tk < tl.cnt && m0 + r < M) {
                const int yr = yrow ? yrow[tl.start + tk] : tl.start + tk;
                float* d = dst + (size_t)yr * ldy + m0 + r;
                const float v = S[(idx / BM) * SROW + r];
                *d = add ? *d + v : v;
            }
        }
        __syncthreads();
    }
}

}  // namespace solo
