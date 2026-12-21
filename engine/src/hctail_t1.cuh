// Candidate hc_tail T=1 (Q6H), v3: no phase A / no first grid barrier, parallel C epilogue.
// Each block computes its B stream's RMS scale locally while B weights are in flight; B reads
// normalized values computed from res/out/nw; C updates res and writes xn/mixed after one barrier.
// Arithmetic order matches the original A/B/C phases bit for bit.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include "q8l.cuh"
#include "dot.cuh"

namespace solo {
namespace hct_t1 {
using namespace hct;

__device__ __forceinline__ uint4 q6h_ld128cg(const uint8_t* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint16_t q6h_ld16cg(const uint8_t* p) {
    unsigned short v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ void q6h_load_cg(const uint8_t* base, int lane, Q6Kw& a, Q6Kw& b) {
    const uint4 v = q6h_ld128cg(base + 16 * lane);
    const uint16_t sc = q6h_ld16cg(base + 512 + 2 * lane);
    uint32_t dd;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(dd) : "l"(base + 576));
    const float d0 = __half2float(__ushort_as_half((uint16_t)dd)) * (float)(int)(int8_t)(sc & 0xff);
    const float d1 = __half2float(__ushort_as_half((uint16_t)(dd >> 16))) * (float)(int)(int8_t)(sc >> 8);
    a.w0 = v.x; a.w1 = v.y; a.d = d0;
    b.w0 = v.z; b.w1 = v.w; b.d = d1;
}
#ifndef HCTV13_PRELOAD
#define HCTV13_PRELOAD 0
#endif
#ifndef HCTV13_POS
#define HCTV13_POS 1
#endif
#ifndef HCTV6_DUMMY
#define HCTV6_DUMMY 0
#endif
#ifdef HCTV13_TS
__device__ unsigned long long g_ts13[64 * 16];
__device__ __forceinline__ void ts13_(int k) {
    if (threadIdx.x == 0) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        g_ts13[blockIdx.x * 16 + k] = t;
    }
}
#define TS13(k) ts13_(k)
#else
#define TS13(k)
#endif

__global__ void __launch_bounds__(NTHR, 1)
k_hc_tail_t1(const uint8_t* __restrict__ Wdi, size_t rbdi, const uint8_t* __restrict__ Wup, size_t rbup,
             float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ inject_in,
             const float* __restrict__ nw, float* __restrict__ xn, float* __restrict__ part,
             float* __restrict__ mixed, float* __restrict__ inject_out, int mode, int nr, float eps,
             float* __restrict__ scale_g, unsigned long long* __restrict__ bar) {
    __shared__ float sh[32];
    __shared__ __align__(16) float lo[NLO];
    __shared__ __align__(16) float xs[2][1024];
    __shared__ float wi_s[4];
    __shared__ float scl_g[4];
    TS13(0);
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * NWARP + (threadIdx.x >> 5);
    const int ng = (nr + 1) / 2;
    const bool hasB = gw < ng * P;
    const int gwb = min(gw, ng * P - 1);
    const int pB = gwb / ng, gB = gwb % ng;
    const bool hasC = gw < E / 2;
    const int i0 = min(gw, E / 2 - 1) * 2;
    const int blockW = blockIdx.x * NWARP;
    const bool need = blockW < ng * P;
    const int pB0 = need ? blockW / ng : 0;
    const int sB = pB0 >> 1;

    if (threadIdx.x < 4) {
        const float oi = inject_in[threadIdx.x];
        wi_s[threadIdx.x] = mode == 2 ? sigm_(oi) * 2.0f : 0.f;
    }
    Q8Lw wb[2][2];
    if (hasB) {
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int r = 0; r < 2; ++r) q8l_load(Wdi + (size_t)min(gB * 2 + r, nr - 1) * rbdi, pB * 2 + k, lane, wb[k][r]);
    }
    Q6Kw wc6[4][2];
    if (hasC) {
#pragma unroll
        for (int s = 0; s < HCTV13_PRELOAD; ++s)
            q6h_load_cg(Wup + (size_t)((size_t)s * (E / 2) + min(i0 / 2, E / 2 - 1)) * Q6H_PAIR, lane, wc6[s][0], wc6[s][1]);
    }
    auto loadRest = [&]() {
        if (hasC) {
#pragma unroll
            for (int s = HCTV13_PRELOAD; s < 4; ++s)
                q6h_load_cg(Wup + (size_t)((size_t)s * (E / 2) + min(i0 / 2, E / 2 - 1)) * Q6H_PAIR, lane, wc6[s][0], wc6[s][1]);
        }
    };
    TS13(1);

    if (need) {
        const float wi = mode == 2 ? sigm_(inject_in[sB]) * 2.0f : 0.f;
        const float* rs = res + (size_t)sB * E;
        float vv[4] = {0.f, 0.f, 0.f, 0.f};
        float ss = 0.f;
        if (threadIdx.x < 512) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + 512 * k;
                const float v = mode == 2 ? __fmaf_rn(out[i], wi, rs[i]) : rs[i];
                vv[k] = v;
                ss += v * v;
            }
        }
        ss = bsum512(ss, sh);
        TS13(2);
        if (threadIdx.x < 512) {
            const float sc = rsqrtf(ss / E + eps);
            if (threadIdx.x == 0) {
                if (blockIdx.x < 52 && (blockIdx.x % 13) == 0) scale_g[blockIdx.x / 13] = sc;
            }
            const int pBmax = (blockW + NWARP - 1) / ng;
            const int nslots = pBmax != pB0 ? 2 : 1;
            for (int slot = 0; slot < nslots; ++slot) {
                const int pp = pB0 + slot;
                if (pp >= P) continue;
                const int off = (pp & 1) * 1024;
                const float va = off == 0 ? vv[0] : vv[2];
                const float vb = off == 0 ? vv[1] : vv[3];
                const int t = threadIdx.x;
                xs[slot][t] = (va * sc) * nw[(size_t)sB * E + off + t];
                xs[slot][t + 512] = (vb * sc) * nw[(size_t)sB * E + off + 512 + t];
            }
        }
        __syncthreads();
    }
    if (HCTV13_POS == 1) loadRest();
    TS13(3);

    if (hasB) {
        const float* xr = &xs[pB - pB0][0];
        float acc[2] = {0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            float xv[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = *(const float4*)(xr + 512 * k + 16 * lane + 4 * i);
                xv[4 * i] = v.x;
                xv[4 * i + 1] = v.y;
                xv[4 * i + 2] = v.z;
                xv[4 * i + 3] = v.w;
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) acc[r] += q8l_dot(wb[k][r], xv);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
            for (int r = 0; r < 2; ++r) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], o);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = gB * 2 + r;
            if (lane == 0 && row < nr) part[(size_t)pB * nr + row] = acc[r];
        }
    }

    TS13(4);
    if (HCTV13_POS == 2) loadRest();
    TS13(5);
    gbar(bar);
    TS13(6);

    if (!need) return;
    if (threadIdx.x < 4) scl_g[threadIdx.x] = scale_g[threadIdx.x];
    for (int j = threadIdx.x; j < NLO; j += NTHR) {
        float v = 0.f;
#pragma unroll
        for (int p = 0; p < P; ++p) v += __ldcg(part + (size_t)p * nr + j);
        lo[j] = silu_(v * 0.25f);
    }
    if (nr > NLO && blockIdx.x == 0 && threadIdx.x < 4) {
        const int j = NLO + threadIdx.x;
        float v = 0.f;
        for (int p = 0; p < P; ++p) v += __ldcg(part + (size_t)p * nr + j);
        inject_out[threadIdx.x] = v * 0.25f;
    }
    __syncthreads();
    TS13(7);
    if (!hasC) return;
    float x8[8];
    {
        const float4 a = *(const float4*)(&lo[8 * lane]);
        const float4 b = *(const float4*)(&lo[8 * lane + 4]);
        x8[0] = a.x; x8[1] = a.y; x8[2] = a.z; x8[3] = a.w;
        x8[4] = b.x; x8[5] = b.y; x8[6] = b.z; x8[7] = b.w;
    }
    float g0[4], g1[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) g0[s] = q6k_dot(wc6[s][0], x8);
#pragma unroll
    for (int s = 0; s < 4; ++s) g1[s] = q6k_dot(wc6[s][1], x8);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            g0[s] += __shfl_xor_sync(0xffffffffu, g0[s], o);
            g1[s] += __shfl_xor_sync(0xffffffffu, g1[s], o);
        }
    }
    float xv_l0 = 0.f, xv_l1 = 0.f, sig_l0 = 0.f, sig_l1 = 0.f;
    if (lane < 4) {
        const size_t o = (size_t)lane * E + i0;
        const float wi = mode == 2 ? wi_s[lane] : 0.f;
        const float2 r = *(const float2*)(res + o);
        const float2 oo = *(const float2*)(out + i0);
        const float2 ww = *(const float2*)(nw + o);
        const float v0 = mode == 2 ? __fmaf_rn(oo.x, wi, r.x) : r.x;
        const float v1 = mode == 2 ? __fmaf_rn(oo.y, wi, r.y) : r.y;
        if (mode == 2) *(float2*)(res + o) = make_float2(v0, v1);
        const float sc = scl_g[lane];
        xv_l0 = (v0 * sc) * ww.x;
        xv_l1 = (v1 * sc) * ww.y;
        *(float2*)(xn + o) = make_float2(xv_l0, xv_l1);
        const float gs0 = lane == 0 ? g0[0] : lane == 1 ? g0[1] : lane == 2 ? g0[2] : g0[3];
        const float gs1 = lane == 0 ? g1[0] : lane == 1 ? g1[1] : lane == 2 ? g1[2] : g1[3];
        sig_l0 = sigm_(gs0);
        sig_l1 = sigm_(gs1);
    }
    const float xv00 = __shfl_sync(0xffffffffu, xv_l0, 0);
    const float xv01 = __shfl_sync(0xffffffffu, xv_l0, 1);
    const float xv02 = __shfl_sync(0xffffffffu, xv_l0, 2);
    const float xv03 = __shfl_sync(0xffffffffu, xv_l0, 3);
    const float s00 = __shfl_sync(0xffffffffu, sig_l0, 0);
    const float s01 = __shfl_sync(0xffffffffu, sig_l0, 1);
    const float s02 = __shfl_sync(0xffffffffu, sig_l0, 2);
    const float s03 = __shfl_sync(0xffffffffu, sig_l0, 3);
    const float xv10 = __shfl_sync(0xffffffffu, xv_l1, 0);
    const float xv11 = __shfl_sync(0xffffffffu, xv_l1, 1);
    const float xv12 = __shfl_sync(0xffffffffu, xv_l1, 2);
    const float xv13 = __shfl_sync(0xffffffffu, xv_l1, 3);
    const float s10 = __shfl_sync(0xffffffffu, sig_l1, 0);
    const float s11 = __shfl_sync(0xffffffffu, sig_l1, 1);
    const float s12 = __shfl_sync(0xffffffffu, sig_l1, 2);
    const float s13 = __shfl_sync(0xffffffffu, sig_l1, 3);
    if (lane == 0) {
        float acc0 = xv00 * s00;
        acc0 += xv01 * s01;
        acc0 += xv02 * s02;
        acc0 += xv03 * s03;
        mixed[i0] = acc0 * 0.25f;
        float acc1 = xv10 * s10;
        acc1 += xv11 * s11;
        acc1 += xv12 * s12;
        acc1 += xv13 * s13;
        mixed[i0 + 1] = acc1 * 0.25f;
    }
    TS13(8);
}
}  // namespace hct_t1
}  // namespace solo
