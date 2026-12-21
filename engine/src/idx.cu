// Project Neo: the QSA indexer (block selection for long context), after llama.cpp's build_qsa_sel and
// llama_memory_hybrid_idx (src/models/qwen4exp.cpp, src/llama-memory-hybrid-idx.cpp, MIT, commit d264076).
// Differences, all at equal or higher precision: llama.cpp caches the raw indexer keys in the K cache type
// (q8_0 here); this engine keeps the raw keys of the open block and the pooled keys in fp32.
#include "ops.h"
#include "util.h"
#include "bscan.cuh"
#include "dequant.cuh"
#include <cuda_fp16.h>

#include <algorithm>
#include <vector>

namespace solo {

namespace {

constexpr int ID = 128;  // indexer head dim

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float bsum128(float v) {  // 128 threads
    __shared__ float sh[4];
    v = wsum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    return sh[0] + sh[1] + sh[2] + sh[3];
}

// pooled keys: block b at pk + (b / 1024) * kst + (b % 1024) * 128 (kst = 1024 * 128: one plain array)
__device__ __forceinline__ size_t pk_at(int b, size_t kst) { return (size_t)(b >> 10) * kst + (size_t)(b & 1023) * ID; }

// rms-normalize x (one value per thread of 128) times w, then neox rope of the first n_rot dims at pos
__device__ float norm_rope(float x, const float* w, int d, int pos, float eps, float base, int n_rot) {
    __shared__ float buf[ID];
    const float ss = bsum128(x * x);
    x = (x * rsqrtf(ss / ID + eps)) * w[d];
    buf[d] = x;
    __syncthreads();
    const int half = n_rot / 2;
    if (d < n_rot) {
        const int i = d < half ? d : d - half;
        const float theta = (float)pos * powf(powf(base, -2.0f / n_rot), (float)i);
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = buf[i], x1 = buf[i + half];
        x = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    __syncthreads();
    return x;
}

__global__ void k_idx_pool(const float* __restrict__ kraw, const float* __restrict__ ring, float* __restrict__ pk, size_t kst,
                           const float* __restrict__ w, const int* __restrict__ dpos, int T, float eps, float base, int n_rot) {
    const int pos0 = *dpos;
    const int b_hi = (pos0 + T - 4) >= 0 ? (pos0 + T - 4) / 4 : -1;
    const int b = pos0 / 4 + blockIdx.x;
    if (b > b_hi) return;
    const int d = threadIdx.x;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p = 4 * b + i;
        v[i] = p >= pos0 ? kraw[(size_t)(p - pos0) * ID + d] : ring[(p % 8) * ID + d];
    }
    const float mean = (((v[0] + v[1]) + v[2]) + v[3]) * 0.25f;
    pk[pk_at(b, kst) + d] = norm_rope(mean, w, d, 4 * b, eps, base, n_rot);
}

__global__ void k_idx_pool_ring(const float* __restrict__ kraw, float* __restrict__ ring, float* __restrict__ pk,
                                 size_t kst, const float* __restrict__ w, const int* __restrict__ dpos, int T,
                                 float eps, float base, int n_rot) {
    const int pos0 = *dpos;
    const int b_hi = (pos0 + T - 4) >= 0 ? (pos0 + T - 4) / 4 : -1;
    const int b = pos0 / 4 + blockIdx.x;
    const int d = threadIdx.x;
    if (b <= b_hi) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = 4 * b + i;
            v[i] = p >= pos0 ? kraw[(size_t)(p - pos0) * ID + d] : ring[(p % 8) * ID + d];
        }
        const float mean = (((v[0] + v[1]) + v[2]) + v[3]) * 0.25f;
        pk[pk_at(b, kst) + d] = norm_rope(mean, w, d, 4 * b, eps, base, n_rot);
    }
    // T == 1: the separate ring kernel only writes this token's raw key
    ring[(pos0 % 8) * ID + d] = kraw[d];
}

__global__ void k_idx_ring(const float* __restrict__ kraw, float* __restrict__ ring, const int* __restrict__ dpos, int T) {
    const int pos0 = *dpos;
    const int d = threadIdx.x;
    for (int p = max(pos0, pos0 + T - 8); p < pos0 + T; ++p) ring[(p % 8) * ID + d] = kraw[(size_t)(p - pos0) * ID + d];
}

// ---- qsa_prep body (same arithmetic as k_qsa_prep in ops.cu), callable from the fused score kernel ----
constexpr int QHD = 256;
__device__ __forceinline__ float qp_wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float qp_wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float qp_bsum(float v) {
    __shared__ float sh[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = qp_wsum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    v = lane < nw ? sh[lane] : 0.f;
    return qp_wsum(v);
}
__device__ void qp_fwht(float* v, int n, int tid) {
    for (int h = 1; h < n; h <<= 1) {
        __syncthreads();
        float a = 0.f, b = 0.f;
        int i = 0;
        const bool lead = (tid & h) == 0;
        if (lead) {
            i = tid;
            a = v[i];
            b = v[i + h];
        }
        __syncthreads();
        if (lead) {
            v[i] = a + b;
            v[i + h] = a - b;
        }
    }
    __syncthreads();
}
__device__ __forceinline__ void qsa_prep_dev(int t, int hh, const float* __restrict__ qf, const float* __restrict__ kin,
                                             const float* __restrict__ vin, const float* __restrict__ q_norm,
                                             const float* __restrict__ k_norm, float* __restrict__ q_out, KVView kv,
                                             const int* __restrict__ dpos, int n_head, int n_kv, float eps,
                                             float rope_base, int n_rot) {
    const int d = threadIdx.x;
    const int pos = *dpos + t;
    __shared__ float buf[QHD];
    const bool is_q = hh < n_head;
    const bool is_k = !is_q && hh < n_head + n_kv;
    float x;
    if (is_q) x = qf[(size_t)t * n_head * 2 * QHD + hh * 2 * QHD + d];
    else if (is_k) x = kin[(size_t)t * n_kv * QHD + (hh - n_head) * QHD + d];
    else x = vin[(size_t)t * n_kv * QHD + (hh - n_head - n_kv) * QHD + d];
    if (is_q || is_k) {
        const float ss = qp_bsum(x * x);
        const float scale = rsqrtf(ss / QHD + eps);
        x = (x * scale) * (is_q ? q_norm[d] : k_norm[d]);
        buf[d] = x;
        __syncthreads();
        const int half = n_rot / 2;
        if (d < n_rot) {
            const int i = d < half ? d : d - half;
            const float theta_scale = powf(rope_base, -2.0f / n_rot);
            const float theta = (float)pos * powf(theta_scale, (float)i);
            const float c = cosf(theta), s = sinf(theta);
            const float x0 = buf[i], x1 = buf[i + half];
            x = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
        }
        __syncthreads();
    }
    if (kv.int8) {
        buf[d] = x;
        const int n = is_q || is_k ? QHD : 64;
        const int base = is_q || is_k ? 0 : (d & ~63);
        __syncthreads();
        qp_fwht(buf + base, n, d - base);
        x = buf[d] * (is_q || is_k ? 0.0625f : 0.125f);
    }
    if (is_q) {
        q_out[((size_t)t * n_head + hh) * QHD + d] = x;
        return;
    }
    const int h = is_k ? hh - n_head : hh - n_head - n_kv;
    void* cache = is_k ? kv.k : kv.v;
    if (kv.int8) {
        const float amax = qp_wmax(fabsf(x));
        const float dd = amax / 127.0f;
        const float id = dd ? 1.0f / dd : 0.0f;
        const int row = kv.ring > 0 ? pos % kv.ring : pos;
        block_q8_0* blk = (block_q8_0*)cache + ((size_t)row * n_kv + h) * (QHD / 32) + d / 32;
        blk->qs[d % 32] = (int8_t)roundf(x * id);
        if ((d % 32) == 0) blk->d = __float2half(dd);
    } else {
        ((half*)cache)[((size_t)pos * n_kv + h) * QHD + d] = __float2half(x);
    }
}

__global__ void __launch_bounds__(256) k_idx_score_qprep(
    const float* __restrict__ q, const float* __restrict__ pk, size_t kst, float* __restrict__ sc,
    const int* __restrict__ dpos, int t1, int heads, int nvmax, int gx, const float* __restrict__ qf,
    const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ qsa_qnorm,
    const float* __restrict__ qsa_knorm, float* __restrict__ q_out, KVView kv, int n_head, int n_kv, float eps,
    float rope_base, int n_rot) {
    if (blockIdx.x < gx) {
        const int pos0 = *dpos + t1;
        const int t = blockIdx.y;
        const int lane = threadIdx.x & 31;
        const int nv = (pos0 + t + 1) / 4;
        float qv[4][4];
        for (int h = 0; h < heads && h < 4; ++h) {
            const float4 f = *(const float4*)(q + ((size_t)t * heads + h) * ID + lane * 4);
            qv[h][0] = f.x; qv[h][1] = f.y; qv[h][2] = f.z; qv[h][3] = f.w;
        }
        const float wgt = 1.0f / sqrtf((float)ID);
        const int nwarp = gx * (blockDim.x >> 5);
        for (int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); b < nv; b += nwarp) {
            const float4 k = *(const float4*)(pk + pk_at(b, kst) + lane * 4);
            float ssum = 0.f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float dd = qv[h][0] * k.x + qv[h][1] * k.y + qv[h][2] * k.z + qv[h][3] * k.w;
                dd = wsum(dd);
                ssum += fmaxf(dd, 0.f) * wgt;
            }
            if (lane == 0) sc[(size_t)t * nvmax + b] = ssum;
        }
    } else {
        qsa_prep_dev(blockIdx.y, blockIdx.x - gx, qf, kin, vin, qsa_qnorm, qsa_knorm, q_out, kv, dpos, n_head, n_kv,
                     eps, rope_base, n_rot);
    }
}

__global__ void k_idx_q(float* __restrict__ q, const float* __restrict__ w, const int* __restrict__ dpos, float eps, float base, int n_rot) {
    const int t = blockIdx.x, h = blockIdx.y, heads = gridDim.y;
    const int d = threadIdx.x;
    float* r = q + ((size_t)t * heads + h) * ID;
    const float x = norm_rope(r[d], w, d, *dpos + t, eps, base, n_rot);
    r[d] = x;
}

// score[t][b] = sum_h relu(q_th . pk_b) / sqrt(128), b < nv_t; one warp per (t, b), 4 dims per lane
__global__ void k_idx_score(const float* __restrict__ q, const float* __restrict__ pk, size_t kst, float* __restrict__ sc,
                            const int* __restrict__ dpos, int t1, int heads, int nvmax) {
    const int pos0 = *dpos + t1;
    const int t = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int nv = (pos0 + t + 1) / 4;
    float qv[4][4];
    for (int h = 0; h < heads && h < 4; ++h) {
        const float4 f = *(const float4*)(q + ((size_t)t * heads + h) * ID + lane * 4);
        qv[h][0] = f.x; qv[h][1] = f.y; qv[h][2] = f.z; qv[h][3] = f.w;
    }
    const float wgt = 1.0f / sqrtf((float)ID);
    const int nwarp = gridDim.x * (blockDim.x >> 5);
    for (int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); b < nv; b += nwarp) {
        const float4 k = *(const float4*)(pk + pk_at(b, kst) + lane * 4);
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dd = qv[h][0] * k.x + qv[h][1] * k.y + qv[h][2] * k.z + qv[h][3] * k.w;
            dd = wsum(dd);
            s += fmaxf(dd, 0.f) * wgt;
        }
        if (lane == 0) sc[(size_t)t * nvmax + b] = s;
    }
}

// Prompt version (windows of 17+ tokens): the same scores as a tiled product, 32 tokens x 4 heads against 128 blocks per
// block of threads, 16 dims per stage, two stage buffers. A thread owns 2 tokens (8 query rows) and 8 blocks. fp32; the
// 128 products of a score are added in dim order instead of as 32 lane sums (a regrouping).
__global__ void __launch_bounds__(256, 1) k_idx_score_t(const float* __restrict__ q, const float* __restrict__ pk, size_t kst,
                                                        float* __restrict__ sc, const int* __restrict__ dpos, int t1, int T,
                                                        int nvmax) {
    constexpr int DS = 16, SP = DS + 4, RQ = 8, RK = 8, NX = 16, NY = 16;  // SP: the uint4 of neighbour rows on other banks
    const int pos0 = *dpos + t1, t0 = blockIdx.y * 32, b0 = blockIdx.x * 128, tid = threadIdx.x;
    if (b0 >= (pos0 + min(T, t0 + 32)) / 4) return;
    __shared__ __align__(16) float Q[2][128][SP], P[2][128][SP];
    const int tx = tid % NX, ty = tid / NX;  // blocks tx + 16 j, query rows 8 ty + i (tokens 2 ty, 2 ty + 1)
    float acc[RQ][RK];
#pragma unroll
    for (int i = 0; i < RQ; ++i)
#pragma unroll
        for (int j = 0; j < RK; ++j) acc[i][j] = 0.f;
    const bool hi = tid >= 128;  // values 8-15 of a stage's 16 dims
    const int row = tid & 127;
    const bool qok = t0 + row / 4 < T, kok = b0 + row < nvmax;
    const float* qs = q + ((size_t)(qok ? t0 * 4 + row : 0)) * ID + 8 * hi;
    const float* ks = pk + pk_at(kok ? b0 + row : 0, kst) + 8 * hi;
    float4 a0, a1, c0, c1;
    auto load = [&](int d) {
        a0 = *(const float4*)(qs + d), a1 = *(const float4*)(qs + d + 4);
        c0 = *(const float4*)(ks + d), c1 = *(const float4*)(ks + d + 4);
    };
    auto store = [&](int b) {
        *(float4*)&Q[b][row][8 * hi] = a0, *(float4*)&Q[b][row][8 * hi + 4] = a1;
        *(float4*)&P[b][row][8 * hi] = c0, *(float4*)&P[b][row][8 * hi + 4] = c1;
    };
    load(0);
    store(0);
    __syncthreads();
    for (int s = 0; s < ID / DS; ++s) {
        const int b = s & 1;
        load(s + 1 < ID / DS ? (s + 1) * DS : 0);
#pragma unroll
        for (int e = 0; e < DS; e += 2) {
            float2 kv[RK];
#pragma unroll
            for (int j = 0; j < RK; ++j) kv[j] = *(const float2*)&P[b][tx + NX * j][e];
#pragma unroll
            for (int i = 0; i < RQ; ++i) {
                const float2 qv = *(const float2*)&Q[b][RQ * ty + i][e];
#pragma unroll
                for (int j = 0; j < RK; ++j) acc[i][j] = fmaf(qv.x, kv[j].x, acc[i][j]);
#pragma unroll
                for (int j = 0; j < RK; ++j) acc[i][j] = fmaf(qv.y, kv[j].y, acc[i][j]);
            }
        }
        store(b ^ 1);
        __syncthreads();
    }
    const float wgt = 1.0f / sqrtf((float)ID);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int t = t0 + 2 * ty + u, nv = t < T ? (pos0 + t + 1) / 4 : 0;
#pragma unroll
        for (int j = 0; j < RK; ++j) {
            const int b = b0 + tx + NX * j;
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < 4; ++h) s += fmaxf(acc[4 * u + h][j], 0.f) * wgt;
            if (b < nv) sc[(size_t)t * nvmax + b] = s;
        }
    }
}

// The `top` best of n entries (radix select on the non-negative float bits; ties: the lower index first), all 1,024 threads:
// get(i, &u) gives entry i's bits or false, emit(rank, i, u) receives the taken ones, ranks in index order. Returns their count.
template <class G, class E>
__device__ __forceinline__ int select_top(int n, int top, G get, E emit) {
    __shared__ int hist[256];
    __shared__ unsigned sh_prefix;
    __shared__ int sh_rem, sh_cnt;
    unsigned prefix = 0, mask = 0;
    int rem = top;
    if (n <= top) {  // all valid entries; the radix cutoff never triggers when there are fewer than top
        int base = 0;
        for (int b0 = 0; b0 < n; b0 += blockDim.x) {
            const int b = b0 + threadIdx.x;
            unsigned u = 0;
            const bool ok = b < n && get(b, &u);
            int tot;
            const int pos = bscan((int)ok, &tot);
            if (ok) emit(base + pos, b, u);
            base += tot;
        }
        return base;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int b = threadIdx.x; b < n; b += blockDim.x) {
            unsigned u;
            if (get(b, &u) && (u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            const int lane = threadIdx.x, base = 255 - 8 * lane;
            int sum = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) sum += hist[base - i];
            int pref = sum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, pref, o);
                if (lane >= o) pref += y;
            }
            const int before = pref - sum;
            if (before < rem && rem <= pref) {
                int cum = before, dgt = base;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int cnt = hist[base - i];
                    if (cum + cnt >= rem) {
                        dgt = base - i;
                        break;
                    }
                    cum += cnt;
                }
                sh_prefix = prefix | ((unsigned)dgt << shift);
                sh_rem = rem - cum;
                sh_cnt = hist[dgt];
            }
        }
        __syncthreads();
        prefix = sh_prefix;
        rem = sh_rem;
        mask |= 255u << shift;
    }
    const unsigned thr = prefix;
    int base = 0, eq_seen = 0;
    if (rem == sh_cnt) {
        // Unique cutoff: cache each chunk's take mask, prefix per (chunk, warp) once, then emit without
        // repeating a block scan per chunk. Keeps the same index order and emitted data.
        constexpr int MAXC = 80, NW = 32;
        __shared__ unsigned wmasks[MAXC][NW];
        __shared__ unsigned short pfx[MAXC][NW];
        __shared__ int ctot[MAXC], cbase[MAXC];
        const int nc = (n + (int)blockDim.x - 1) / (int)blockDim.x;
        if (nc <= MAXC) {
            const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
            for (int c = 0; c < nc; ++c) {
                const int b = c * (int)blockDim.x + (int)threadIdx.x;
                unsigned u = 0;
                const bool ok = b < n && get(b, &u);
                const bool take = ok && u >= thr;
                const unsigned m = __ballot_sync(0xffffffffu, take);
                if (lane == 0) wmasks[c][wp] = m;
            }
            __syncthreads();
            for (int c = wp; c < nc; c += (int)(blockDim.x >> 5)) {
                const int z = __popc(wmasks[c][lane]);
                int pref = z;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_up_sync(0xffffffffu, pref, o);
                    if (lane >= o) pref += y;
                }
                pfx[c][lane] = (unsigned short)pref;
                if (lane == 31) ctot[c] = pref;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                int acc = 0;
                for (int c = 0; c < nc; ++c) { cbase[c] = acc; acc += ctot[c]; }
            }
            __syncthreads();
            for (int c = 0; c < nc; ++c) {
                const unsigned m = wmasks[c][wp];
                if ((m >> lane) & 1u) {
                    const int b = c * (int)blockDim.x + (int)threadIdx.x;
                    const int before = wp ? (int)pfx[c][wp - 1] : 0;
                    const int pos = cbase[c] + before + __popc(m & ((1u << lane) - 1u));
                    unsigned u = 0;
                    get(b, &u);
                    emit(pos, b, u);
                }
            }
            return cbase[nc - 1] + ctot[nc - 1];
        }
        for (int b0 = 0; b0 < n; b0 += blockDim.x) {
            const int b = b0 + threadIdx.x;
            unsigned u = 0;
            const bool ok = b < n && get(b, &u);
            const bool take = ok && u >= thr;
            int tot;
            const int pos = bscan((int)take, &tot);
            if (take) emit(base + pos, b, u);
            base += tot;
        }
        return base;
    }
    for (int b0 = 0; b0 < n; b0 += blockDim.x) {
        const int b = b0 + threadIdx.x;
        unsigned u = 0;
        const bool ok = b < n && get(b, &u);
        const int is_eq = ok && u == thr;
        int eq_tot;
        const int eq_before = bscan(is_eq, &eq_tot);
        const int take = ok && (u > thr || (is_eq && eq_seen + eq_before < rem));
        int tot;
        const int pos = bscan(take, &tot);
        if (take) emit(base + pos, b, u);
        base += tot;
        eq_seen += eq_tot;
    }
    return base;
}

// the selected blocks' cells ascending, then the tail
__device__ __forceinline__ void put_block(int* cl, int r, int b) {
    cl[4 * r] = 4 * b;
    cl[4 * r + 1] = 4 * b + 1;
    cl[4 * r + 2] = 4 * b + 2;
    cl[4 * r + 3] = 4 * b + 3;
}
__device__ __forceinline__ void put_tail(int* cl, int* ncell, int p, int nv, int top) {
    const int ntail = (p + 1) % 4;
    if (threadIdx.x < ntail) cl[4 * top + threadIdx.x] = 4 * nv + threadIdx.x;
    if (threadIdx.x == 0) *ncell = 4 * top + ntail;
}

// one block per token; sc, cells, ncell start at token t1 of the chunk
__global__ void __launch_bounds__(1024) k_idx_select(const float* __restrict__ sc, int* __restrict__ cells, int* __restrict__ ncell,
                                                     const int* __restrict__ dpos, int t1, int stride, int top, int lmax) {
    const int t = blockIdx.x, p = *dpos + t1 + t, nv = (p + 1) / 4;
    if (nv <= top) {
        if (threadIdx.x == 0) ncell[t] = -1;
        return;
    }
    const float* s = sc + (size_t)t * stride;
    int* cl = cells + (size_t)t * lmax;
    select_top(nv, top, [&](int i, unsigned* u) { *u = __float_as_uint(fmaxf(s[i], 0.f)); return true; },
               [&](int r, int i, unsigned) { put_block(cl, r, i); });
    put_tail(cl, ncell + t, p, nv, top);
}

// The same selection spread over the card, for decode windows in a long context. Level 1, grid (tiles, T): the best `top` of each
// tile of TS blocks, as (bits, block) pairs in block order, -1 = none. Level 2, one block per token: the best of those. The
// best `top` overall are among their tiles' best, and the lower index still wins ties.
constexpr int TS = 8192;
__global__ void __launch_bounds__(1024) k_idx_sel1(const float* __restrict__ sc, int2* __restrict__ cand, const int* __restrict__ dpos,
                                                   int stride, int top) {
    const int g = blockIdx.x, t = blockIdx.y, nv = (*dpos + t + 1) / 4, n = max(0, min(TS, nv - g * TS));
    const float* s = sc + (size_t)t * stride + g * TS;
    int2* c = cand + ((size_t)t * gridDim.x + g) * top;
    const int k = select_top(n, top, [&](int i, unsigned* u) { *u = __float_as_uint(fmaxf(s[i], 0.f)); return true; },
                             [&](int r, int i, unsigned u) { c[r] = make_int2((int)u, g * TS + i); });
    for (int i = threadIdx.x; i < top; i += 1024)
        if (i >= k) c[i] = make_int2(0, -1);
}
__global__ void __launch_bounds__(1024) k_idx_sel2(const int2* __restrict__ cand, int tiles, int* __restrict__ cells,
                                                   int* __restrict__ ncell, const int* __restrict__ dpos, int top, int lmax) {
    const int t = blockIdx.x, p = *dpos + t, nv = (p + 1) / 4;
    if (nv <= top) {
        if (threadIdx.x == 0) ncell[t] = -1;
        return;
    }
    const int2* c = cand + (size_t)t * tiles * top;
    int* cl = cells + (size_t)t * lmax;
    select_top(tiles * top, top, [&](int i, unsigned* u) { const int2 x = c[i]; *u = (unsigned)x.x; return x.y >= 0; },
               [&](int r, int i, unsigned) { put_block(cl, r, c[i].y); });
    put_tail(cl, ncell + t, p, nv, top);
}

// test: scores on a coarse grid, so that many blocks tie at the cut
__global__ void k_coarse(const float* __restrict__ s, float* __restrict__ o, size_t n, float step) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) o[i] = floorf(s[i] / step) * step;
}

// test (SOLO_SEL_CHECK): the one-block selection on the same scores must give the same lists; counts threshold ties
void idx_sel_check(const float* scores, int nv, const int* cl, const int* nc, const int* dpos, int T, int top, int lmax, cudaStream_t st) {
    static int *d = nullptr, *dn = nullptr;
    static long calls = 0, rows = 0, ties = 0, tied_rows = 0;
    if (!d) {
        CK(cudaMalloc(&d, (size_t)16 * lmax * 4));
        CK(cudaMalloc(&dn, 64));
    }
    k_idx_select<<<T, 1024, 0, st>>>(scores, d, dn, dpos, 0, nv, top, lmax);
    std::vector<int> a((size_t)T * lmax), b(a.size()), na(T), nb(T);
    std::vector<float> s((size_t)T * nv);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(a.data(), cl, a.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), d, b.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(na.data(), nc, T * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(nb.data(), dn, T * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s.data(), scores, s.size() * 4, cudaMemcpyDeviceToHost));
    for (int t = 0; t < T; ++t) {
        if (na[t] != nb[t]) throw std::runtime_error("selection check: counts differ");
        if (na[t] < 0) continue;
        for (int i = 0; i < na[t]; ++i)
            if (a[(size_t)t * lmax + i] != b[(size_t)t * lmax + i]) throw std::runtime_error(fmt("selection check: token %d cell %d differs", t, i));
        float lowest = 1e30f;
        for (int i = 0; i < top; ++i) lowest = std::min(lowest, std::max(0.f, s[(size_t)t * nv + a[(size_t)t * lmax + 4 * i] / 4]));
        long in = 0, all = 0;
        for (int i = 0; i < top; ++i) in += std::max(0.f, s[(size_t)t * nv + a[(size_t)t * lmax + 4 * i] / 4]) == lowest;
        const int last = nv - 1;  // blocks every token of the window sees, except the newest few
        for (int i = 0; i < last - 4; ++i) all += std::max(0.f, s[(size_t)t * nv + i]) == lowest;
        ++rows;
        if (all > in) ++tied_rows, ties += all - in;
    }
    if (++calls % 1000 == 0)
        fprintf(stderr, "selection check: %ld calls, %ld token lists identical, %ld of them with ties at the cut (%ld blocks left out)%c", calls, rows, tied_rows, ties, 10);
}

}  // namespace

void idx_pool(const float* kraw, float* ring, float* pk, size_t kst, const float* k_norm, const int* dpos, int T, float eps,
              float rope_base, int n_rot, cudaStream_t st) {
    if (T == 1) {
        k_idx_pool_ring<<<1, ID, 0, st>>>(kraw, ring, pk, kst, k_norm, dpos, T, eps, rope_base, n_rot);
        return;
    }
    // a chunk of T tokens completes at most T/4 + 1 blocks; blocks past the last complete one return at once
    k_idx_pool<<<T / 4 + 1, ID, 0, st>>>(kraw, ring, pk, kst, k_norm, dpos, T, eps, rope_base, n_rot);
    k_idx_ring<<<1, ID, 0, st>>>(kraw, ring, dpos, T);
}

static void idx_select_impl(float* q, const float* q_norm, const float* pk, size_t kst, float* scores, size_t score_cap, int nvmax, int* cells, int* ncell,
                const int* dpos, int pos0, int T, int heads, int top_blocks, int lmax, float eps, float rope_base, int n_rot,
                cudaStream_t st, bool use_prep, const float* qf, const float* kin, const float* vin, const float* qsa_qnorm,
                const float* qsa_knorm, float* q_out, KVView kv, int n_head, int n_kv) {
    if (heads != 4) throw std::runtime_error("indexer: 4 heads expected");
    k_idx_q<<<dim3(T, heads), ID, 0, st>>>(q, q_norm, dpos, eps, rope_base, n_rot);
    const int nv = pos0 >= 0 ? std::min(nvmax, (pos0 + T) / 4 + 1) : nvmax;  // blocks in use: the score rows' length
    const int wb = 8;  // warps per block
    static const int gx_cap = env_int("SOLO_IDX_GX", 256);
    const int gx = std::min(std::max(1, (nv + wb - 1) / wb), gx_cap);
    static const int tiled = env_int("SOLO_IDX_T", 1);  // 0 = the one-warp-per-(token, block) kernel for prompts too
    static const int two = env_int("SOLO_IDX_SEL2", 2 * TS);  // two-level selection for windows from this many blocks on (0 = off)
    const size_t fit = score_cap / nv;
    const int n = fit >= (size_t)T ? T : (int)(fit / 32 * 32);
    if (n < 1) throw std::runtime_error("indexer: score scratch too small");
    for (int t1 = 0; t1 < T; t1 += n) {
        const int m = std::min(n, T - t1);
        const float* qq = q + (size_t)t1 * heads * ID;
        int *cl = cells + (size_t)t1 * lmax, *nc = ncell + t1;
        if (tiled && T > 16)
            k_idx_score_t<<<dim3((nv + 127) / 128, (m + 31) / 32), 256, 0, st>>>(qq, pk, kst, scores, dpos, t1, m, nv);
        else if (use_prep) {
            const int np = n_head + 2 * n_kv;
            k_idx_score_qprep<<<dim3(gx + np, m), wb * 32, 0, st>>>(qq, pk, kst, scores, dpos, t1, heads, nv, gx, qf, kin, vin,
                                                                    qsa_qnorm, qsa_knorm, q_out, kv, n_head, n_kv, eps, rope_base, n_rot);
        } else
            k_idx_score<<<dim3(gx, m), wb * 32, 0, st>>>(qq, pk, kst, scores, dpos, t1, heads, nv);
        const int tiles = (nv + TS - 1) / TS;
        const size_t so = ((size_t)T * nv + 3) / 4 * 4;
        if (two > 0 && nv >= two && n == T && T <= 16 && so + (size_t)T * tiles * top_blocks * 2 <= score_cap) {
            int2* cand = (int2*)(scores + so);
            k_idx_sel1<<<dim3(tiles, T), 1024, 0, st>>>(scores, cand, dpos, nv, top_blocks);
            k_idx_sel2<<<T, 1024, 0, st>>>(cand, tiles, cl, nc, dpos, top_blocks, lmax);
            static const int chk = env_int("SOLO_SEL_CHECK", 0);  // test: both selections on the same scores
            if (chk) {
                idx_sel_check(scores, nv, cl, nc, dpos, T, top_blocks, lmax, st);
                // the same on rounded copies of the scores (3 steps), which tie at the cut nearly always
                static float* co = nullptr;
                static int2* ca = nullptr;
                static int *c2 = nullptr, *n2 = nullptr;
                if (!co) {
                    CK(cudaMalloc(&co, (size_t)16 * nvmax * 4));
                    CK(cudaMalloc(&ca, (size_t)16 * (nvmax / TS + 1) * top_blocks * 8));
                    CK(cudaMalloc(&c2, (size_t)16 * lmax * 4));
                    CK(cudaMalloc(&n2, 64));
                }
                for (float step : {0.01f, 0.25f, 4.f}) {
                    k_coarse<<<256, 256, 0, st>>>(scores, co, (size_t)T * nv, step);
                    k_idx_sel1<<<dim3(tiles, T), 1024, 0, st>>>(co, ca, dpos, nv, top_blocks);
                    k_idx_sel2<<<T, 1024, 0, st>>>(ca, tiles, c2, n2, dpos, top_blocks, lmax);
                    idx_sel_check(co, nv, c2, n2, dpos, T, top_blocks, lmax, st);
                }
            }
        } else {
            k_idx_select<<<m, 1024, 0, st>>>(scores, cl, nc, dpos, t1, nv, top_blocks, lmax);
        }
    }
}

void idx_select(float* q, const float* q_norm, const float* pk, size_t kst, float* scores, size_t score_cap, int nvmax, int* cells, int* ncell,
                const int* dpos, int pos0, int T, int heads, int top_blocks, int lmax, float eps, float rope_base, int n_rot,
                cudaStream_t st) {
    idx_select_impl(q, q_norm, pk, kst, scores, score_cap, nvmax, cells, ncell, dpos, pos0, T, heads, top_blocks, lmax, eps,
                    rope_base, n_rot, st, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, KVView{}, 0, 0);
}

void idx_select_qsa_prep(float* q, const float* q_norm, const float* pk, size_t kst, float* scores, size_t score_cap, int nvmax, int* cells, int* ncell,
                const int* dpos, int pos0, int T, int heads, int top_blocks, int lmax, float eps, float rope_base, int n_rot,
                const float* qf, const float* kin, const float* vin, const float* qsa_qnorm, const float* qsa_knorm,
                float* q_out, KVView kv, int n_head, int n_kv, cudaStream_t st) {
    if (T != 1) throw std::runtime_error("idx_select_qsa_prep: T must be 1");
    idx_select_impl(q, q_norm, pk, kst, scores, score_cap, nvmax, cells, ncell, dpos, pos0, T, heads, top_blocks, lmax, eps,
                    rope_base, n_rot, st, true, qf, kin, vin, qsa_qnorm, qsa_knorm, q_out, kv, n_head, n_kv);
}

}  // namespace solo
