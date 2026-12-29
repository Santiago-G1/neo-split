// Project Muse: CPU-vs-GPU self test for q8_0 KV cache + prefill attention.
#include "attn_test.h"
#include "attn.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace muse {

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

std::vector<float> rnd(size_t n, uint64_t seed, float lo = -0.8f, float hi = 0.8f) {
    std::vector<float> v(n);
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const uint32_t u = (uint32_t) (s >> 32);
        v[i] = lo + (hi - lo) * ((float) u / 4294967295.0f);
    }
    return v;
}

// Replicates the q8_0 block quantization used by k_kv_store.
std::vector<float> quant_dequant(const std::vector<float> & x, int positions, int nkv) {
    const int blocks = 128 / 32;
    std::vector<float> out(x.size());
    for (int p = 0; p < positions; ++p) {
        for (int h = 0; h < nkv; ++h) {
            const size_t row = ((size_t) p * nkv + h) * 128;
            for (int blk = 0; blk < blocks; ++blk) {
                float amax = 0.f;
                for (int k = 0; k < 32; ++k) amax = std::max(amax, fabsf(x[row + blk * 32 + k]));
                const float scale = amax > 0.f ? amax / 127.f : 0.f;
                const __half hs = __float2half_rn(scale);
                const float sd = __half2float(hs);
                const float inv = scale > 0.f ? 1.f / scale : 0.f;
                for (int k = 0; k < 32; ++k) {
                    int q = 0;
                    if (inv > 0.f) {
                        float y = x[row + blk * 32 + k] * inv;
                        y = fminf(127.f, fmaxf(-127.f, roundf(y)));
                        q = (int) y;
                    }
                    out[row + blk * 32 + k] = sd * (float) q;
                }
            }
        }
    }
    return out;
}

std::vector<float> attn_ref(const std::vector<float> & q, const std::vector<float> & k,
                            const std::vector<float> & v, int P, int N, int nq, int nkv,
                            int window, bool is_swa, float scale) {
    std::vector<float> out((size_t) N * nq * 128);
    const int group = nq / nkv;
    for (int t = 0; t < N; ++t) {
        const int qpos = P + t;
        const int lower = is_swa ? std::max(0, qpos - window + 1) : 0;
        for (int qh = 0; qh < nq; ++qh) {
            const int kh = qh / group;
            std::vector<float> scores((size_t) qpos - lower + 1);
            float mx = -INFINITY;
            for (int kp = lower; kp <= qpos; ++kp) {
                float dot = 0.f;
                for (int d = 0; d < 128; ++d) {
                    dot += q[((size_t) t * nq + qh) * 128 + d] *
                           k[((size_t) kp * nkv + kh) * 128 + d];
                }
                const float sc = dot * scale;
                scores[(size_t) (kp - lower)] = sc;
                mx = std::max(mx, sc);
            }
            float sum = 0.f;
            for (float & sc : scores) { sc = expf(sc - mx); sum += sc; }
            for (int d = 0; d < 128; ++d) {
                float acc = 0.f;
                for (int kp = lower; kp <= qpos; ++kp) {
                    acc += scores[(size_t) (kp - lower)] * v[((size_t) kp * nkv + kh) * 128 + d];
                }
                out[((size_t) t * nq + qh) * 128 + d] = acc / sum;
            }
        }
    }
    return out;
}

float max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float m = 0.f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, fabsf(a[i] - b[i]));
    return m;
}

} // namespace

int attn_selftest() {
    const int P = 6, N = 5;
    const int nq = 4, nkv = 2, T = P + N;
    const int window = 4;
    const float scale = 1.f / sqrtf(128.f);

    const std::vector<float> Q = rnd((size_t) N * nq * 128, 101);
    const std::vector<float> K = rnd((size_t) T * nkv * 128, 102);
    const std::vector<float> V = rnd((size_t) T * nkv * 128, 103);
    const std::vector<float> Kq = quant_dequant(K, T, nkv);
    const std::vector<float> Vq = quant_dequant(V, T, nkv);

    float * dQ = nullptr, * dK = nullptr, * dV = nullptr, * dOut = nullptr;
    ck(cudaMalloc(&dQ, Q.size() * sizeof(float)), "malloc Q");
    ck(cudaMalloc(&dK, K.size() * sizeof(float)), "malloc K");
    ck(cudaMalloc(&dV, V.size() * sizeof(float)), "malloc V");
    ck(cudaMalloc(&dOut, (size_t) N * nq * 128 * sizeof(float)), "malloc out");
    ck(cudaMemcpy(dQ, Q.data(), Q.size() * sizeof(float), cudaMemcpyHostToDevice), "copy Q");
    ck(cudaMemcpy(dK, K.data(), K.size() * sizeof(float), cudaMemcpyHostToDevice), "copy K");
    ck(cudaMemcpy(dV, V.data(), V.size() * sizeof(float), cudaMemcpyHostToDevice), "copy V");

    int fail = 0;
    for (int swa = 0; swa <= 1; ++swa) {
        KVCacheView c;
        c.n_kv_heads = nkv;
        c.head_dim = 128;
        c.is_swa = swa != 0;
        c.capacity = swa ? window + N : T;
        const size_t bytes = (size_t) c.capacity * nkv * 4 * 34;
        ck(cudaMalloc((void **) &c.k, bytes), "malloc K cache");
        ck(cudaMalloc((void **) &c.v, bytes), "malloc V cache");
        ck(cudaMemset(c.k, 0, bytes), "zero K cache");
        ck(cudaMemset(c.v, 0, bytes), "memset V cache");

        kv_cache_store(c, dK, dV, P, 0);
        kv_cache_store(c, dK + (size_t) P * nkv * 128, dV + (size_t) P * nkv * 128, N, P);
        attention_prefill(dQ, c, dOut, N, nq, P, window, scale);
        ck(cudaDeviceSynchronize(), "attention sync");

        std::vector<float> got((size_t) N * nq * 128);
        ck(cudaMemcpy(got.data(), dOut, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy out");
        const auto ref = attn_ref(Q, Kq, Vq, P, N, nq, nkv, window, swa != 0, scale);
        const float err = max_diff(got, ref);
        const bool ok = err <= 2e-4f;
        printf("attention_%s max_abs_err=%.6g tol=2e-4 %s\n", swa ? "swa" : "full", err, ok ? "OK" : "FAIL");
        if (!ok) fail++;
        cudaFree(c.k);
        cudaFree(c.v);
    }

    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dOut);

    // Larger case: multiple query blocks, GQA group 8, and SWA ring wrap.
    {
        const int P2 = 80, N2 = 128, nq2 = 16, nkv2 = 2, T2 = P2 + N2;
        const int window2 = 64;
        const std::vector<float> Q2 = rnd((size_t) N2 * nq2 * 128, 201);
        const std::vector<float> K2 = rnd((size_t) T2 * nkv2 * 128, 202);
        const std::vector<float> V2 = rnd((size_t) T2 * nkv2 * 128, 203);
        const std::vector<float> Kq2 = quant_dequant(K2, T2, nkv2);
        const std::vector<float> Vq2 = quant_dequant(V2, T2, nkv2);

        float * dQ2 = nullptr, * dK2 = nullptr, * dV2 = nullptr, * dOut2 = nullptr;
        ck(cudaMalloc(&dQ2, Q2.size() * sizeof(float)), "malloc Q2");
        ck(cudaMalloc(&dK2, K2.size() * sizeof(float)), "malloc K2");
        ck(cudaMalloc(&dV2, V2.size() * sizeof(float)), "malloc V2");
        ck(cudaMalloc(&dOut2, (size_t) N2 * nq2 * 128 * sizeof(float)), "malloc out2");
        ck(cudaMemcpy(dQ2, Q2.data(), Q2.size() * sizeof(float), cudaMemcpyHostToDevice), "copy Q2");
        ck(cudaMemcpy(dK2, K2.data(), K2.size() * sizeof(float), cudaMemcpyHostToDevice), "copy K2");
        ck(cudaMemcpy(dV2, V2.data(), V2.size() * sizeof(float), cudaMemcpyHostToDevice), "copy V2");

        for (int swa = 0; swa <= 1; ++swa) {
            KVCacheView c;
            c.n_kv_heads = nkv2;
            c.head_dim = 128;
            c.is_swa = swa != 0;
            c.capacity = swa ? window2 + N2 : T2;
            const size_t bytes = (size_t) c.capacity * nkv2 * 4 * 34;
            ck(cudaMalloc((void **) &c.k, bytes), "malloc K cache2");
            ck(cudaMalloc((void **) &c.v, bytes), "malloc V cache2");
            ck(cudaMemset(c.k, 0, bytes), "zero K cache2");
            ck(cudaMemset(c.v, 0, bytes), "memset V cache2");

            kv_cache_store(c, dK2, dV2, P2, 0);
            kv_cache_store(c, dK2 + (size_t) P2 * nkv2 * 128, dV2 + (size_t) P2 * nkv2 * 128, N2, P2);
            attention_prefill(dQ2, c, dOut2, N2, nq2, P2, window2, scale);
            ck(cudaDeviceSynchronize(), "attention sync2");
            std::vector<float> got((size_t) N2 * nq2 * 128);
            ck(cudaMemcpy(got.data(), dOut2, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy out2");
            const auto ref = attn_ref(Q2, Kq2, Vq2, P2, N2, nq2, nkv2, window2, swa != 0, scale);
            const float err = max_diff(got, ref);
            const bool ok = err <= 5e-4f;
            printf("attention_%s_N128 max_abs_err=%.6g tol=5e-4 %s\n", swa ? "swa" : "full", err,
                   ok ? "OK" : "FAIL");
            if (!ok) fail++;
            cudaFree(c.k);
            cudaFree(c.v);
        }
        cudaFree(dQ2); cudaFree(dK2); cudaFree(dV2); cudaFree(dOut2);
    }

    // GQA16 full attention with split-KV forced on (small context via env).
    {
        const int P3 = 6, N3 = 5, nq3 = 32, nkv3 = 2, T3 = P3 + N3;
        const int window3 = 2048;
        const std::vector<float> Q3 = rnd((size_t) N3 * nq3 * 128, 301);
        const std::vector<float> K3 = rnd((size_t) T3 * nkv3 * 128, 302);
        const std::vector<float> V3 = rnd((size_t) T3 * nkv3 * 128, 303);
        const std::vector<float> Kq3 = quant_dequant(K3, T3, nkv3);
        const std::vector<float> Vq3 = quant_dequant(V3, T3, nkv3);

        float * dQ3 = nullptr, * dK3 = nullptr, * dV3 = nullptr, * dOut3 = nullptr;
        ck(cudaMalloc(&dQ3, Q3.size() * sizeof(float)), "malloc Q3");
        ck(cudaMalloc(&dK3, K3.size() * sizeof(float)), "malloc K3");
        ck(cudaMalloc(&dV3, V3.size() * sizeof(float)), "malloc V3");
        ck(cudaMalloc(&dOut3, (size_t) N3 * nq3 * 128 * sizeof(float)), "malloc out3");
        ck(cudaMemcpy(dQ3, Q3.data(), Q3.size() * sizeof(float), cudaMemcpyHostToDevice), "copy Q3");
        ck(cudaMemcpy(dK3, K3.data(), K3.size() * sizeof(float), cudaMemcpyHostToDevice), "copy K3");
        ck(cudaMemcpy(dV3, V3.data(), V3.size() * sizeof(float), cudaMemcpyHostToDevice), "copy V3");
        KVCacheView c;
        c.n_kv_heads = nkv3;
        c.head_dim = 128;
        c.is_swa = false;
        c.capacity = T3;
        const size_t bytes = (size_t) c.capacity * nkv3 * 4 * 34;
        ck(cudaMalloc((void **) &c.k, bytes), "malloc K cache3");
        ck(cudaMalloc((void **) &c.v, bytes), "malloc V cache3");
        ck(cudaMemset(c.k, 0, bytes), "zero K cache3");
        ck(cudaMemset(c.v, 0, bytes), "zero V cache3");
        kv_cache_store(c, dK3, dV3, P3, 0);
        kv_cache_store(c, dK3 + (size_t) P3 * nkv3 * 128, dV3 + (size_t) P3 * nkv3 * 128, N3, P3);

        std::vector<float> got_off((size_t) N3 * nq3 * 128), got_on((size_t) N3 * nq3 * 128);
        setenv("MUSE_ATTN_SPLIT_MIN_CTX", "0", 1);
        setenv("MUSE_ATTN_SPLIT", "0", 1);
        attention_prefill(dQ3, c, dOut3, N3, nq3, P3, window3, scale);
        ck(cudaDeviceSynchronize(), "attention split off sync");
        ck(cudaMemcpy(got_off.data(), dOut3, got_off.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy out off");
        setenv("MUSE_ATTN_SPLIT", "1", 1);
        attention_prefill(dQ3, c, dOut3, N3, nq3, P3, window3, scale);
        ck(cudaDeviceSynchronize(), "attention split on sync");
        ck(cudaMemcpy(got_on.data(), dOut3, got_on.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy out on");
        unsetenv("MUSE_ATTN_SPLIT");
        unsetenv("MUSE_ATTN_SPLIT_MIN_CTX");
        const auto ref3 = attn_ref(Q3, Kq3, Vq3, P3, N3, nq3, nkv3, window3, false, scale);
        const float err_on = max_diff(got_on, ref3);
        const float err_off = max_diff(got_off, ref3);
        const float diff = max_diff(got_on, got_off);
        const bool ok = err_on <= 2e-3f && diff <= 2e-3f;
        printf("attention_split_g16 ref_err=%.6g off_err=%.6g split_diff=%.6g tol=2e-3 %s\n",
               err_on, err_off, diff, ok ? "OK" : "FAIL");
        if (!ok) fail++;
        cudaFree(c.k); cudaFree(c.v);
        cudaFree(dQ3); cudaFree(dK3); cudaFree(dV3); cudaFree(dOut3);
    }

    // GQA16 SWA with split-KV forced on, lower masking, and ring wrap.
    {
        const int P3 = 6, N3 = 5, nq3 = 32, nkv3 = 2, T3 = P3 + N3;
        const int window3 = 4;
        const std::vector<float> Q3 = rnd((size_t) N3 * nq3 * 128, 401);
        const std::vector<float> K3 = rnd((size_t) T3 * nkv3 * 128, 402);
        const std::vector<float> V3 = rnd((size_t) T3 * nkv3 * 128, 403);
        const std::vector<float> Kq3 = quant_dequant(K3, T3, nkv3);
        const std::vector<float> Vq3 = quant_dequant(V3, T3, nkv3);

        float * dQ3 = nullptr, * dK3 = nullptr, * dV3 = nullptr, * dOut3 = nullptr;
        ck(cudaMalloc(&dQ3, Q3.size() * sizeof(float)), "malloc Q3s");
        ck(cudaMalloc(&dK3, K3.size() * sizeof(float)), "malloc K3s");
        ck(cudaMalloc(&dV3, V3.size() * sizeof(float)), "malloc V3s");
        ck(cudaMalloc(&dOut3, (size_t) N3 * nq3 * 128 * sizeof(float)), "malloc out3s");
        ck(cudaMemcpy(dQ3, Q3.data(), Q3.size() * sizeof(float), cudaMemcpyHostToDevice), "copy Q3s");
        ck(cudaMemcpy(dK3, K3.data(), K3.size() * sizeof(float), cudaMemcpyHostToDevice), "copy K3s");
        ck(cudaMemcpy(dV3, V3.data(), V3.size() * sizeof(float), cudaMemcpyHostToDevice), "copy V3s");
        KVCacheView c;
        c.n_kv_heads = nkv3;
        c.head_dim = 128;
        c.is_swa = true;
        c.capacity = window3 + N3;
        const size_t bytes = (size_t) c.capacity * nkv3 * 4 * 34;
        ck(cudaMalloc((void **) &c.k, bytes), "malloc K cache3s");
        ck(cudaMalloc((void **) &c.v, bytes), "malloc V cache3s");
        ck(cudaMemset(c.k, 0, bytes), "zero K cache3s");
        ck(cudaMemset(c.v, 0, bytes), "zero V cache3s");
        kv_cache_store(c, dK3, dV3, P3, 0);
        kv_cache_store(c, dK3 + (size_t) P3 * nkv3 * 128, dV3 + (size_t) P3 * nkv3 * 128, N3, P3);

        std::vector<float> got_off((size_t) N3 * nq3 * 128), got_on((size_t) N3 * nq3 * 128);
        setenv("MUSE_ATTN_SPLIT_MIN_CTX", "0", 1);
        setenv("MUSE_ATTN_SWA_SPLIT_MIN_CTX", "0", 1);
        setenv("MUSE_ATTN_SPLIT", "0", 1);
        attention_prefill(dQ3, c, dOut3, N3, nq3, P3, window3, scale);
        ck(cudaDeviceSynchronize(), "attention split swa off sync");
        ck(cudaMemcpy(got_off.data(), dOut3, got_off.size() * sizeof(float), cudaMemcpyDeviceToHost),
           "copy out swa off");
        setenv("MUSE_ATTN_SPLIT", "1", 1);
        attention_prefill(dQ3, c, dOut3, N3, nq3, P3, window3, scale);
        ck(cudaDeviceSynchronize(), "attention split swa on sync");
        ck(cudaMemcpy(got_on.data(), dOut3, got_on.size() * sizeof(float), cudaMemcpyDeviceToHost),
           "copy out swa on");
        unsetenv("MUSE_ATTN_SPLIT");
        unsetenv("MUSE_ATTN_SPLIT_MIN_CTX");
        unsetenv("MUSE_ATTN_SWA_SPLIT_MIN_CTX");
        const auto ref3 = attn_ref(Q3, Kq3, Vq3, P3, N3, nq3, nkv3, window3, true, scale);
        const float err_on = max_diff(got_on, ref3);
        const float err_off = max_diff(got_off, ref3);
        const float diff = max_diff(got_on, got_off);
        const bool ok = err_on <= 2e-3f && diff <= 2e-3f;
        printf("attention_split_g16_swa ref_err=%.6g off_err=%.6g split_diff=%.6g tol=2e-3 %s\n",
               err_on, err_off, diff, ok ? "OK" : "FAIL");
        if (!ok) fail++;
        cudaFree(c.k); cudaFree(c.v);
        cudaFree(dQ3); cudaFree(dK3); cudaFree(dV3); cudaFree(dOut3);
    }

    printf("attn_selftest: %s\n", fail == 0 ? "PASS" : "FAIL");
    return fail == 0 ? 0 : 1;
}

} // namespace muse
