// Project Muse: CPU-vs-GPU self tests for the Muse ops.
#include "ops_test.h"
#include "ops.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace muse {

namespace {

constexpr float TEST_EPS = 1e-5f;

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

float * to_dev(const std::vector<float> & v) {
    float * d = nullptr;
    ck(cudaMalloc(&d, v.size() * sizeof(float)), "cudaMalloc");
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    return d;
}

std::vector<float> from_dev(const float * d, size_t n) {
    std::vector<float> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    return v;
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

float max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float m = 0.f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, fabsf(a[i] - b[i]));
    return m;
}

std::vector<float> hadamard(int n) {
    std::vector<float> h((size_t) n * n, 0.f);
    h[0] = 1.f / sqrtf((float) n);
    for (int s = 1; s < n; s <<= 1) {
        for (int i = 0; i < s; ++i) {
            for (int j = 0; j < s; ++j) {
                const float val = h[(size_t) i * n + j];
                h[(size_t) (i + s) * n + j] = val;
                h[(size_t) i * n + (j + s)] = val;
                h[(size_t) (i + s) * n + (j + s)] = -val;
            }
        }
    }
    return h;
}

} // namespace

int ops_selftest() {
    int failed = 0;
    auto report = [&](const char * name, float err, float tol) {
        printf("%-20s max_abs_err=%.6g tol=%.1g %s\n", name, err, tol, err <= tol ? "OK" : "FAIL");
        if (!(err <= tol)) failed++;
    };

    // RMSNorm (with and without weight).
    {
        const int rows = 3, cols = 512;
        const auto x = rnd((size_t) rows * cols, 1);
        const auto w = rnd(cols, 2, 0.5f, 1.5f);
        std::vector<float> ref(x.size()), ref0(x.size());
        for (int r = 0; r < rows; ++r) {
            float ss = 0.f;
            for (int c = 0; c < cols; ++c) { const float v = x[(size_t) r * cols + c]; ss += v * v; }
            const float sc = 1.f / sqrtf(ss / cols + TEST_EPS);
            for (int c = 0; c < cols; ++c) {
                const float v = x[(size_t) r * cols + c] * sc;
                ref0[(size_t) r * cols + c] = v;
                ref[(size_t) r * cols + c] = v * w[c];
            }
        }
        float * dx = to_dev(x); float * dw = to_dev(w); float * dy = nullptr;
        ck(cudaMalloc(&dy, x.size() * sizeof(float)), "malloc");
        rms_norm_f32(dx, dw, rows, cols, TEST_EPS, dy);
        report("rms_norm_w", max_diff(from_dev(dy, x.size()), ref), 2e-5f);
        rms_norm_f32(dx, nullptr, rows, cols, TEST_EPS, dy);
        report("rms_norm", max_diff(from_dev(dy, x.size()), ref0), 2e-5f);
        cudaFree(dx); cudaFree(dw); cudaFree(dy);
    }

    // Per-head QK RMSNorm.
    {
        const int rows = 2, heads = 3, dim = 128;
        const auto x = rnd((size_t) rows * heads * dim, 3);
        const auto w = rnd(dim, 4, 0.5f, 1.5f);
        std::vector<float> ref(x.size());
        for (int r = 0; r < rows; ++r) for (int h = 0; h < heads; ++h) {
            const size_t off = ((size_t) r * heads + h) * dim;
            float ss = 0.f;
            for (int c = 0; c < dim; ++c) { const float v = x[off + c]; ss += v * v; }
            const float sc = 1.f / sqrtf(ss / dim + TEST_EPS);
            for (int c = 0; c < dim; ++c) ref[off + c] = x[off + c] * sc * w[c];
        }
        float * dx = to_dev(x); float * dw = to_dev(w); float * dy = nullptr;
        ck(cudaMalloc(&dy, x.size() * sizeof(float)), "malloc");
        rms_norm_heads_f32(dx, dw, rows, heads, dim, TEST_EPS, dy);
        report("rms_norm_heads", max_diff(from_dev(dy, x.size()), ref), 2e-5f);
        cudaFree(dx); cudaFree(dw); cudaFree(dy);
    }

    // RoPE NORM (adjacent pairs).
    {
        const int rows = 3, heads = 2, dim = 128, n_rot = 128, start = 5;
        const float base = 500000.f;
        const auto x = rnd((size_t) rows * heads * dim, 5);
        std::vector<float> ref = x;
        for (int r = 0; r < rows; ++r) for (int h = 0; h < heads; ++h) {
            const size_t off = ((size_t) r * heads + h) * dim;
            const int pos = start + r;
            for (int j = 0; j < n_rot / 2; ++j) {
                const double theta_scale = pow((double) base, -2.0 / (double) n_rot);
                const double theta = (double) pos * pow(theta_scale, (double) j);
                const float c = (float) cos(theta), s = (float) sin(theta);
                const float x0 = ref[off + 2 * j], x1 = ref[off + 2 * j + 1];
                ref[off + 2 * j] = x0 * c - x1 * s;
                ref[off + 2 * j + 1] = x0 * s + x1 * c;
            }
        }
        float * dx = to_dev(x);
        rope_norm_f32(dx, rows, heads, dim, n_rot, start, base);
        report("rope_norm", max_diff(from_dev(dx, x.size()), ref), 3e-4f);
        cudaFree(dx);
    }

    // Normalized Hadamard rotations (n=128 and n=64).
    for (int n_rot : {128, 64}) {
        const int rows = 2, heads = 2, dim = 128;
        const auto x = rnd((size_t) rows * heads * dim, 6 + n_rot);
        const auto h = hadamard(n_rot);
        std::vector<float> ref(x.size());
        const int nseg = rows * heads * (dim / n_rot);
        for (int seg = 0; seg < nseg; ++seg) {
            const size_t off = (size_t) seg * n_rot;
            for (int k = 0; k < n_rot; ++k) {
                float acc = 0.f;
                for (int j = 0; j < n_rot; ++j) acc += h[(size_t) k * n_rot + j] * x[off + j];
                ref[off + k] = acc;
            }
        }
        float * dx = to_dev(x);
        fwht_rotate_f32(dx, rows, heads, dim, n_rot);
        report(n_rot == 128 ? "fwht_128" : "fwht_64", max_diff(from_dev(dx, x.size()), ref), 2e-4f);
        cudaFree(dx);
    }

    // SwiGLU, attention gate and logit scale/softcap.
    {
        const int64_t n = 1000;
        const auto gate = rnd((size_t) n, 7, -5.f, 5.f);
        const auto up = rnd((size_t) n, 8, -2.f, 2.f);
        std::vector<float> ref(n), refg(n);
        for (int64_t i = 0; i < n; ++i) {
            ref[(size_t) i] = (gate[(size_t) i] / (1.f + expf(-gate[(size_t) i]))) * up[(size_t) i];
            refg[(size_t) i] = up[(size_t) i] / (1.f + expf(-gate[(size_t) i]));
        }
        float * dg = to_dev(gate); float * du = to_dev(up); float * dy = nullptr;
        ck(cudaMalloc(&dy, (size_t) n * sizeof(float)), "malloc");
        swiglu_f32(dg, du, n, dy);
        report("swiglu", max_diff(from_dev(dy, (size_t) n), ref), 2e-5f);
        sigmoid_gate_f32(du, dg, n, dy);
        report("sigmoid_gate", max_diff(from_dev(dy, (size_t) n), refg), 2e-5f);
        cudaFree(dg); cudaFree(du); cudaFree(dy);

        const auto lx = rnd((size_t) n, 9, -30.f, 30.f);
        const float scale = 0.1961161345f, cap = 20.f;
        std::vector<float> ref3((size_t) n);
        for (int64_t i = 0; i < n; ++i) ref3[(size_t) i] = cap * tanhf(lx[(size_t) i] * scale / cap);
        float * dlg = to_dev(lx);
        logits_scale_softcap_f32(dlg, n, scale, cap);
        report("logits_softcap", max_diff(from_dev(dlg, (size_t) n), ref3), 2e-5f);
        cudaFree(dlg);
    }

    // add
    {
        const int64_t n = 1000;
        const auto a = rnd((size_t) n, 10);
        const auto b = rnd((size_t) n, 11);
        std::vector<float> ref((size_t) n);
        for (int64_t i = 0; i < n; ++i) ref[(size_t) i] = a[(size_t) i] + b[(size_t) i];
        float * da = to_dev(a); float * db = to_dev(b); float * dy = nullptr;
        ck(cudaMalloc(&dy, (size_t) n * sizeof(float)), "malloc");
        add_f32(da, db, n, dy);
        report("add", max_diff(from_dev(dy, (size_t) n), ref), 1e-5f);
        cudaFree(da); cudaFree(db); cudaFree(dy);
    }

    // NLL per row against logsumexp.
    {
        const int rows = 3, nv = 257;
        const auto lx = rnd((size_t) rows * nv, 12, -8.f, 8.f);
        const int targets_host[3] = {0, 123, 256};
        std::vector<float> ref(rows);
        for (int r = 0; r < rows; ++r) {
            const float * l = lx.data() + (size_t) r * nv;
            float mx = l[0];
            for (int i = 1; i < nv; ++i) mx = std::max(mx, l[i]);
            float sum = 0.f;
            for (int i = 0; i < nv; ++i) sum += expf(l[i] - mx);
            ref[r] = mx + logf(sum) - l[targets_host[r]];
        }
        float * dl = to_dev(lx);
        int * dt = nullptr;
        ck(cudaMalloc(&dt, rows * sizeof(int)), "malloc targets");
        ck(cudaMemcpy(dt, targets_host, rows * sizeof(int), cudaMemcpyHostToDevice), "copy targets");
        float * dn = nullptr;
        ck(cudaMalloc(&dn, rows * sizeof(float)), "malloc nll");
        nll_targets_f32(dl, dt, rows, nv, dn);
        report("nll_targets", max_diff(from_dev(dn, rows), ref), 2e-4f);
        cudaFree(dl); cudaFree(dt); cudaFree(dn);
    }

    printf("ops_selftest: %s\n", failed == 0 ? "PASS" : "FAIL");
    return failed == 0 ? 0 : 1;
}

} // namespace muse
