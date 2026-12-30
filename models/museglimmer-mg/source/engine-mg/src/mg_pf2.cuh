// mg_pf2.cuh (21 Dec 2026, night): reading's product, "a warp shares its tokens". In k_gemm every lane loads its own 8 rows of weights and its
// own 8 tokens from shared memory: 16 LDS.128 for 256 HFMA2, and the P100's 16 load/store units a block of 64 cores make that the limit
// (~62 % of the f16 peak). Here lane l keeps rows l RL .. of the tile and warp w tokens w TL ..: all lanes of a warp read the same x (one
// broadcast), only the weights are the lane's own. The arithmetic is k_gemm's (weights decoded to f16 once a k-step of 64 columns,
// f16 sums of 32 products a half, then f32), the columns of a k-step in their own order for every row (k_gemm starts each lane at another
// eighth), so the last bits differ from k_gemm's, not the precision.
#pragma once
#include "mg_pf.cuh"

namespace mg {

template <class P, int RL, int TL, int WPB = 8, int FK = 1>
__global__ void __launch_bounds__(WPB * 32) k_gemm2(const P p) {
    constexpr int NT = WPB * 32, BM = 32 * RL, BT = WPB * TL, UPT = 2 * BM / NT, XPT = BT * 8 / NT;
    static_assert((2 * BM) % NT == 0 && (BT * 8) % NT == 0 && TL % 8 == 0, "mg_pf2: tile shape");
    __shared__ __align__(16) uint4 sw[BM * 8];
    __shared__ __align__(16) uint4 sx[BT * 8];
    typename P::Tile c;
    if (!p.template setup<BM, BT>(c)) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (c.r0 >= p.M) return;
    // a row's 8 units turned by its lane: the 8 lanes of a pass read 8 different 16-byte columns of banks
    auto at = [](int row, int cu) { return row * 8 + ((cu + row / RL) & 7); };
    Raw raw[UPT];
    uint4 xv[XPT];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int u = tid + j * NT;
            p.wload(c, u >> 1, u & 1, k0, raw[j]);
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const uint4* xr = p.xrow(c, (tid + j * NT) >> 3);
            xv[j] = xr ? __ldg(xr + (k0 >> 3) + ((tid + j * NT) & 7)) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    float s[TL][RL];
    half2 a[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < RL; ++r) s[i][r] = 0.f, a[i][r] = u2h(0u);
    fetch(0);
    for (int k0 = 0; k0 < p.K; k0 += KS) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int u = tid + j * NT, lr = u >> 1, h = u & 1;
            uint4 o[4];
            p.wdec(c, raw[j], k0, h, o);
            sw[at(lr, 2 * h)] = o[0];
            sw[at(lr, 2 * h + 1)] = o[1];
            sw[at(lr, 4 + 2 * h)] = o[2];
            sw[at(lr, 5 + 2 * h)] = o[3];
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int v = tid + j * NT;
            sx[v] = make_uint4(xv[j].y, xv[j].z, xv[j].w, xv[j].x);   // a quarter turn (k_gemm's trick for the register banks)
        }
        if (k0 + KS < p.K) fetch(k0 + KS);
        __syncthreads();
#pragma unroll
        for (int cu = 0; cu < 8; ++cu) {
            uint4 wr[RL];
#pragma unroll
            for (int r = 0; r < RL; ++r) wr[r] = sw[at(lane * RL + r, cu)];
#pragma unroll
            for (int i0 = 0; i0 < TL; i0 += 8) {
                uint4 xr[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) xr[i] = sx[(warp * TL + i0 + i) * 8 + cu];
#define MG_PF_MAC(F, G)             \
    _Pragma("unroll") for (int i = 0; i < 8; ++i) _Pragma("unroll") for (int r = 0; r < RL; ++r) a[i0 + i][r] = __hfma2(u2h(wr[r].F), u2h(xr[i].G), a[i0 + i][r]);
                MG_PF_MAC(x, w) MG_PF_MAC(y, x) MG_PF_MAC(z, y) MG_PF_MAC(w, z)
#undef MG_PF_MAC
            }
        }
        if (FK == 1 || (k0 / KS) % FK == FK - 1 || k0 + KS >= p.K) fold<TL, RL>(a, s);
    }
    // the rows of a lane lie side by side
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        const int t = warp * TL + i;
        if (t >= c.nt) break;
        float* y = p.Y + (size_t) (c.t0 + t) * p.ldy + c.r0 + lane * RL;
        if (c.r0 + lane * RL + RL <= p.M && (p.ldy & 3) == 0) {
#pragma unroll
            for (int r = 0; r < RL; r += 4) *(float4*) (y + r) = make_float4(s[i][r], s[i][r + 1], s[i][r + 2], s[i][r + 3]);
        } else {
#pragma unroll
            for (int r = 0; r < RL; ++r)
                if (c.r0 + lane * RL + r < p.M) y[r] = s[i][r];
        }
    }
}

}  // namespace mg

namespace mg {
// k_gemm3 (21 Dec, night): no register bank conflicts. The P100 reads a register from bank number % 4, two operands from one bank cost a
// cycle more; a 16-byte load puts components x, y, z, w in banks 0..3. k_gemm's one sum a (token, row) goes through all four components,
// so whatever its bank, it meets w's there once in four (35 % of the HFMA2 had a conflict, counted in the SASS). Two sums: one for the
// columns of components x, y (w's banks 0, 1, x's 3, 0 by the quarter turn: bank 2 is free), one for z, w (banks 2, 3 and 1, 2: bank 0).
// Each keeps half the products (16 a half of a k-step): less rounding than k_gemm, not more.
template <class P, int RL, int TL, int WPB>
__global__ void __launch_bounds__(WPB * 32) k_gemm3(const P p) {
    constexpr int NT = WPB * 32, BM = 32 * RL, BT = WPB * TL, UPT = (2 * BM + NT - 1) / NT, XPT = (BT * 8 + NT - 1) / NT;
    __shared__ __align__(16) uint4 sw[BM * 8];
    __shared__ __align__(16) uint4 sx[BT * 8];
    typename P::Tile c;
    if (!p.template setup<BM, BT>(c)) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (c.r0 >= p.M) return;
    auto at = [](int row, int cu) { return row * 8 + ((cu + row / RL) & 7); };
    Raw raw[UPT];
    uint4 xv[XPT];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int u = tid + j * NT;
            if (u < 2 * BM) p.wload(c, u >> 1, u & 1, k0, raw[j]);
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int v = tid + j * NT;
            const uint4* xr = v < BT * 8 ? p.xrow(c, v >> 3) : nullptr;
            xv[j] = xr ? __ldg(xr + (k0 >> 3) + (v & 7)) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    float s[TL][RL];
#pragma unroll
    for (int i = 0; i < TL; ++i)
#pragma unroll
        for (int r = 0; r < RL; ++r) s[i][r] = 0.f;
    fetch(0);
    for (int k0 = 0; k0 < p.K; k0 += KS) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < UPT; ++j) {
            const int u = tid + j * NT, lr = u >> 1, h = u & 1;
            if (u >= 2 * BM) continue;
            uint4 o[4];
            p.wdec(c, raw[j], k0, h, o);
            sw[at(lr, 2 * h)] = o[0];
            sw[at(lr, 2 * h + 1)] = o[1];
            sw[at(lr, 4 + 2 * h)] = o[2];
            sw[at(lr, 5 + 2 * h)] = o[3];
        }
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int v = tid + j * NT;
            if (v < BT * 8) sx[v] = make_uint4(xv[j].y, xv[j].z, xv[j].w, xv[j].x);
        }
        if (k0 + KS < p.K) fetch(k0 + KS);
        half2 a[TL][RL], b[TL][RL];
#pragma unroll
        for (int i = 0; i < TL; ++i)
#pragma unroll
            for (int r = 0; r < RL; ++r) a[i][r] = b[i][r] = u2h(0u);
        __syncthreads();
#pragma unroll
        for (int cu = 0; cu < 8; ++cu) {
            uint4 wr[RL], xr[TL];
#pragma unroll
            for (int r = 0; r < RL; ++r) wr[r] = sw[at(lane * RL + r, cu)];
#pragma unroll
            for (int i = 0; i < TL; ++i) xr[i] = sx[(warp * TL + i) * 8 + cu];
#define MG_PF_MAC(A, F, G)             \
    _Pragma("unroll") for (int i = 0; i < TL; ++i) _Pragma("unroll") for (int r = 0; r < RL; ++r) A[i][r] = __hfma2(u2h(wr[r].F), u2h(xr[i].G), A[i][r]);
            MG_PF_MAC(a, x, w) MG_PF_MAC(b, z, y) MG_PF_MAC(a, y, x) MG_PF_MAC(b, w, z)
#undef MG_PF_MAC
        }
#pragma unroll
        for (int i = 0; i < TL; ++i)
#pragma unroll
            for (int r = 0; r < RL; ++r) {
                const float2 f = __half22float2(a[i][r]), g = __half22float2(b[i][r]);
                s[i][r] += (f.x + f.y) + (g.x + g.y);
            }
    }
#pragma unroll
    for (int i = 0; i < TL; ++i) {
        const int t = warp * TL + i;
        if (t >= c.nt) break;
        float* y = p.Y + (size_t) (c.t0 + t) * p.ldy + c.r0 + lane * RL;
        if (c.r0 + lane * RL + RL <= p.M && (p.ldy & 3) == 0 && RL % 4 == 0) {
#pragma unroll
            for (int r = 0; r < RL; r += 4) *(float4*) (y + r) = make_float4(s[i][r], s[i][r + 1], s[i][r + 2], s[i][r + 3]);
        } else {
#pragma unroll
            for (int r = 0; r < RL; ++r)
                if (c.r0 + lane * RL + r < p.M) y[r] = s[i][r];
        }
    }
}
}  // namespace mg
