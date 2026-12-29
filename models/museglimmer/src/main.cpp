// Project Muse: prefill foundation probe: GGUF loader + Q4_K half2 GEMM test/benchmark.
#include "gguf.h"
#include "prefill_gemm.h"
#include "ops.h"
#include "attn.h"
#include "ops_test.h"
#include "attn_test.h"
#include "engine.h"
#include "draft.h"
#include "serve.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <thread>
#include <exception>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace muse;

namespace {

void ck(cudaError_t err, const char * what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

std::vector<uint8_t> read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const std::streamsize n = f.tellg();
    f.seekg(0);
    std::vector<uint8_t> data((size_t) n);
    if (!f.read((char *) data.data(), n)) throw std::runtime_error("cannot read " + path);
    return data;
}

void write_file(const std::string & path, const void * data, size_t n) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write((const char *) data, (std::streamsize) n);
    if (!f) throw std::runtime_error("write failed for " + path);
}

void print_tensor(const GGUF & g, const std::string & name) {
    const Tensor & t = g.need(name);
    std::cout << "  " << name << " nd=" << t.nd << " ne=[";
    for (int d = 0; d < t.nd; ++d) std::cout << (d ? "," : "") << t.ne[d];
    std::cout << "] type=" << t.type << " offset=" << t.offset << " bytes=" << t.nbytes << "\n";
}

int cmd_probe(const std::string & model) {
    GGUF g(model);
    const std::string * arch = g.get_str("general.architecture");
    std::cout << "GGUF: kvs=" << g.kvs.size() << " tensors=" << g.tensors.size()
              << " data_start=" << g.data_start << " arch=" << (arch ? *arch : "?") << "\n";
    std::cout << "model: layers=" << g.get_int("muse-glimmer.block_count")
              << " embd=" << g.get_int("muse-glimmer.embedding_length")
              << " ffn=" << g.get_int("muse-glimmer.feed_forward_length")
              << " heads=" << g.get_int("muse-glimmer.attention.head_count")
              << " kv_heads=" << g.get_int("muse-glimmer.attention.head_count_kv")
              << " ctx=" << g.get_int("muse-glimmer.context_length")
              << " swa=" << g.get_int("muse-glimmer.attention.sliding_window")
              << " eps=" << g.get_float("muse-glimmer.attention.layer_norm_rms_epsilon", 0.) << "\n";

    const std::vector<int64_t> pattern = g.kv("muse-glimmer.attention.sliding_window_pattern")->as_ints();
    std::cout << "swa pattern n=" << pattern.size() << " first8=";
    for (size_t i = 0; i < std::min<size_t>(8, pattern.size()); ++i) std::cout << (i ? "," : "") << pattern[i];
    std::cout << "\n";

    const int layers = (int) g.get_int("muse-glimmer.block_count");
    size_t q4k_total = 0, f32_total = 0;
    int nq4k = 0, nf32 = 0;
    for (const auto & e : g.tensors) {
        if (e.second.type == 12) q4k_total += e.second.nbytes, nq4k++;
        else if (e.second.type == 0) f32_total += e.second.nbytes, nf32++;
    }
    std::cout << "tensor bytes: Q4_K=" << nq4k << "/" << q4k_total << " F32=" << nf32 << "/" << f32_total
              << " total=" << q4k_total + f32_total << "\n";

    const char * names[] = {
        "output.weight", "token_embd.weight", "output_norm.weight",
        "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
        "blk.0.attn_gate.weight", "blk.0.attn_output.weight", "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.0.attn_q_norm.weight",
        "blk.0.attn_k_norm.weight", "blk.0.attn_norm.weight", "blk.0.post_attention_norm.weight",
        "blk.0.ffn_norm.weight", "blk.0.post_ffw_norm.weight",
    };
    for (const char * n : names) print_tensor(g, n);

    const int missing_count = [&] {
        int missing = 0;
        auto need = [&](const std::string & n) {
            if (!g.tensor(n)) { std::cerr << "missing tensor " << n << "\n"; missing++; }
        };
        need("output.weight"); need("token_embd.weight"); need("output_norm.weight");
        for (int l = 0; l < layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            need(p + "attn_q.weight"); need(p + "attn_k.weight"); need(p + "attn_v.weight");
            need(p + "attn_gate.weight"); need(p + "attn_output.weight");
            need(p + "ffn_gate.weight"); need(p + "ffn_up.weight"); need(p + "ffn_down.weight");
            need(p + "attn_q_norm.weight"); need(p + "attn_k_norm.weight");
            need(p + "attn_norm.weight"); need(p + "post_attention_norm.weight");
            need(p + "ffn_norm.weight"); need(p + "post_ffw_norm.weight");
        }
        return missing;
    }();
    std::cout << "missing_required=" << missing_count << "\n";
    return missing_count == 0 ? 0 : 1;
}

struct Timing {
    float ms = 0.f;
};

Timing time_call(int reps, const std::function<void()> & fn) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event create");
    ck(cudaEventCreate(&b), "event create");
    ck(cudaEventRecord(a), "event record");
    for (int i = 0; i < reps; ++i) fn();
    ck(cudaEventRecord(b), "event record");
    ck(cudaEventSynchronize(b), "event sync");
    float ms = 0.f;
    ck(cudaEventElapsedTime(&ms, a, b), "event elapsed");
    ck(cudaEventDestroy(a), "event destroy");
    ck(cudaEventDestroy(b), "event destroy");
    return {ms};
}

int cmd_attnbench(int N, int P, int window, int is_swa, int nq, int nkv, int reps, int gqa, int btq) {
    if (N <= 0 || P < 0 || nq <= 0 || nkv <= 0 || reps <= 0) throw std::runtime_error("attnbench: bad args");
    if (nq % nkv != 0) throw std::runtime_error("attnbench: bad GQA geometry");
    const int group = nq / nkv;
    if (gqa != 1 && gqa != 2 && gqa != 4 && gqa != 8) throw std::runtime_error("attnbench: bad gqa");
    if (btq != 8 && btq != 16) throw std::runtime_error("attnbench: bad btq");
    const int T = P + N;
    std::vector<float> Q((size_t) N * nq * 128), K((size_t) T * nkv * 128), V((size_t) T * nkv * 128);
    uint64_t s = 0xabcdef123456789ull;
    auto rnd = [&](std::vector<float> & v) {
        for (float & x : v) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            x = 0.8f * ((float) (uint32_t) (s >> 32) / 4294967295.0f) - 0.4f;
        }
    };
    rnd(Q); rnd(K); rnd(V);

    KVCacheView c;
    c.n_kv_heads = nkv;
    c.head_dim = 128;
    c.is_swa = is_swa != 0;
    c.capacity = c.is_swa ? window + N : T;
    const size_t bytes = (size_t) c.capacity * nkv * 4 * 34;
    ck(cudaMalloc((void **) &c.k, bytes), "malloc K cache");
    ck(cudaMalloc((void **) &c.v, bytes), "malloc V cache");
    ck(cudaMemset(c.k, 0, bytes), "zero K cache");
    ck(cudaMemset(c.v, 0, bytes), "zero V cache");

    float * dQ = nullptr, * dK = nullptr, * dV = nullptr, * dOut = nullptr;
    ck(cudaMalloc(&dQ, Q.size() * sizeof(float)), "malloc Q");
    ck(cudaMalloc(&dK, K.size() * sizeof(float)), "malloc K");
    ck(cudaMalloc(&dV, V.size() * sizeof(float)), "malloc V");
    ck(cudaMalloc(&dOut, (size_t) N * nq * 128 * sizeof(float)), "malloc out");
    ck(cudaMemcpy(dQ, Q.data(), Q.size() * sizeof(float), cudaMemcpyHostToDevice), "copy Q");
    ck(cudaMemcpy(dK, K.data(), K.size() * sizeof(float), cudaMemcpyHostToDevice), "copy K");
    ck(cudaMemcpy(dV, V.data(), V.size() * sizeof(float), cudaMemcpyHostToDevice), "copy V");
    if (P > 0) kv_cache_store(c, dK, dV, P, 0);
    kv_cache_store(c, dK + (size_t) P * nkv * 128, dV + (size_t) P * nkv * 128, N, P);

    const std::string gs = std::to_string(gqa), bs = std::to_string(btq);
    setenv("MUSE_ATTN_GQA", gs.c_str(), 1);
    setenv("MUSE_ATTN_BTQ", bs.c_str(), 1);
    const float scale = 1.f / sqrtf(128.f);
    attention_prefill(dQ, c, dOut, N, nq, P, window, scale);
    ck(cudaDeviceSynchronize(), "attn warmup");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event create");
    ck(cudaEventCreate(&e1), "event create");
    ck(cudaEventRecord(e0), "event record");
    for (int r = 0; r < reps; ++r) attention_prefill(dQ, c, dOut, N, nq, P, window, scale);
    ck(cudaEventRecord(e1), "event record");
    ck(cudaEventSynchronize(e1), "event sync");
    float ms = 0.f;
    ck(cudaEventElapsedTime(&ms, e0, e1), "event elapsed");
    std::cout << "attn N=" << N << " P=" << P << " window=" << window << " swa=" << is_swa
              << " nq=" << nq << " nkv=" << nkv << " gqa=" << gqa << " btq=" << btq
              << " reps=" << reps << " avg_ms=" << (ms / reps) << "\n";
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(c.k); cudaFree(c.v);
    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dOut);
    return 0;
}

int cmd_bench(const std::string & model, const std::string & tensor_name, int N, int reps) {
    GGUF g(model);
    const Tensor & t = g.need(tensor_name);
    if (t.nd != 2 || t.type != 12) throw std::runtime_error("bench tensor must be 2-D Q4_K");
    const int K = (int) t.ne[0];
    const int M = (int) t.ne[1];
    if (K % 256 != 0) throw std::runtime_error("bench K must be a multiple of 256");

    std::cout << "bench " << tensor_name << " M=" << M << " K=" << K << " N=" << N
              << " reps=" << reps << " bytes=" << t.nbytes << "\n";

    std::vector<float> X((size_t) N * K);
    uint64_t state = 0x123456789abcdefull;
    for (size_t i = 0; i < X.size(); ++i) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const uint32_t u = (uint32_t) (state >> 32);
        X[i] = 1.6f * ((float) u / 4294967295.0f) - 0.8f;
    }

    uint8_t * dW = nullptr;
    float * dX = nullptr, * dY = nullptr, * dSinv = nullptr, * dXs16 = nullptr;
    void * dXh = nullptr;
    ck(cudaMalloc(&dW, t.nbytes), "malloc W");
    ck(cudaMalloc(&dX, X.size() * sizeof(float)), "malloc X");
    ck(cudaMalloc(&dXh, (size_t) N * K * sizeof(__half)), "malloc Xh");
    ck(cudaMalloc(&dSinv, (size_t) N * (K / 256) * sizeof(float)), "malloc sinv");
    ck(cudaMalloc(&dXs16, (size_t) N * (K / 16) * sizeof(float)), "malloc xs16");
    ck(cudaMalloc(&dY, (size_t) N * M * sizeof(float)), "malloc Y");
    ck(cudaMemcpy(dW, t.data, t.nbytes, cudaMemcpyHostToDevice), "copy W");
    ck(cudaMemcpy(dX, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice), "copy X");

    // Warm up.
    prepare_activations(dX, N, K, dXh, dSinv, dXs16);
    gemm_q4k_h2_prepared(dW, M, K, dXh, dSinv, dXs16, N, dY, false);
    ck(cudaDeviceSynchronize(), "warmup");

    const Timing prep = time_call(reps, [&] { prepare_activations(dX, N, K, dXh, dSinv, dXs16); });
    const Timing gemm = time_call(reps, [&] {
        gemm_q4k_h2_prepared(dW, M, K, dXh, dSinv, dXs16, N, dY, false);
    });
    const double flops = 2.0 * (double) M * N * K;
    const double prep_ms = prep.ms / reps;
    const double gemm_ms = gemm.ms / reps;
    std::cout << "prep_ms=" << prep_ms << " gemm_ms=" << gemm_ms
              << " gemm_tflops=" << flops / (gemm_ms * 1e-3) / 1e12 << "\n";

    cudaFree(dW); cudaFree(dX); cudaFree(dXh); cudaFree(dSinv); cudaFree(dXs16); cudaFree(dY);
    return 0;
}

int cmd_foldbench(const std::string & model, const std::string & tensor_name, int N, int reps) {
    GGUF g(model);
    const Tensor & t = g.need(tensor_name);
    if (t.nd != 2 || t.type != 12) throw std::runtime_error("foldbench tensor must be 2-D Q4_K");
    const int K = (int) t.ne[0];
    const int M = (int) t.ne[1];
    if (K % 256 != 0) throw std::runtime_error("foldbench K must be a multiple of 256");
    std::vector<float> X((size_t) N * K);
    uint64_t state = 0x123456789abcdefull;
    for (size_t i = 0; i < X.size(); ++i) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        X[i] = 1.6f * ((float) (uint32_t) (state >> 32) / 4294967295.0f) - 0.8f;
    }
    void * dW = nullptr, * dWH = nullptr, * dX16 = nullptr, * dXh = nullptr;
    float * dX = nullptr, * dCs = nullptr, * dY = nullptr, * dY2 = nullptr;
    float * dSinv = nullptr, * dXs16 = nullptr;
    ck(cudaMalloc(&dW, t.nbytes), "malloc W");
    ck(cudaMalloc(&dWH, (size_t) M * K * 2), "malloc WH");
    ck(cudaMalloc(&dX, X.size() * sizeof(float)), "malloc X");
    ck(cudaMalloc(&dX16, (size_t) N * K * 2), "malloc X16");
    ck(cudaMalloc(&dCs, (size_t) N * sizeof(float)), "malloc cs");
    ck(cudaMalloc(&dY, (size_t) N * M * sizeof(float)), "malloc Y");
    ck(cudaMalloc(&dY2, (size_t) N * M * sizeof(float)), "malloc Y2");
    ck(cudaMalloc(&dXh, (size_t) N * K * 2), "malloc Xh");
    ck(cudaMalloc(&dSinv, (size_t) N * (K / 256) * sizeof(float)), "malloc sinv");
    ck(cudaMalloc(&dXs16, (size_t) N * (K / 16) * sizeof(float)), "malloc xs16");
    ck(cudaMemcpy(dW, t.data, t.nbytes, cudaMemcpyHostToDevice), "copy W");
    ck(cudaMemcpy(dX, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice), "copy X");

    prescale_activations_fold(dX, N, K, dX16, dCs);
    dequantize_q4k_half(dW, M, K, dWH);
    gemm_fold_half(dWH, M, K, dX16, dCs, N, dY, false);
    prepare_activations(dX, N, K, dXh, dSinv, dXs16);
    gemm_q4k_h2_prepared((const uint8_t *) dW, M, K, dXh, dSinv, dXs16, N, dY2, false);
    ck(cudaDeviceSynchronize(), "fold warmup");
    std::vector<float> yf((size_t) N * M), yc((size_t) N * M);
    ck(cudaMemcpy(yf.data(), dY, yf.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy Y");
    ck(cudaMemcpy(yc.data(), dY2, yc.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy Y2");
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < yf.size(); ++i) {
        const double d = (double) yf[i] - yc[i];
        num += d * d;
        den += (double) yc[i] * yc[i];
    }
    const double diff_rel = sqrt(num / den);
    const Timing pre = time_call(reps, [&] { prescale_activations_fold(dX, N, K, dX16, dCs); });
    const Timing deq = time_call(reps, [&] { dequantize_q4k_half(dW, M, K, dWH); });
    const Timing gemm = time_call(reps, [&] { gemm_fold_half(dWH, M, K, dX16, dCs, N, dY, false); });
    const Timing cur = time_call(reps, [&] {
        prepare_activations(dX, N, K, dXh, dSinv, dXs16);
        gemm_q4k_h2_prepared((const uint8_t *) dW, M, K, dXh, dSinv, dXs16, N, dY2, false);
    });
    const double flops = 2.0 * (double) M * N * K;
    const double pre_ms = pre.ms / reps, deq_ms = deq.ms / reps, gemm_ms = gemm.ms / reps;
    const double cur_ms = cur.ms / reps;
    std::cout << "fold " << tensor_name << " M=" << M << " K=" << K << " N=" << N
              << " prescale_ms=" << pre_ms << " dequant_ms=" << deq_ms
              << " gemm_ms=" << gemm_ms << " gemm_tflops=" << flops / (gemm_ms * 1e-3) / 1e12
              << " current_ms=" << cur_ms << " current_tflops=" << flops / (cur_ms * 1e-3) / 1e12
              << " diff_rel=" << diff_rel << "\n";
    cudaFree(dW); cudaFree(dWH); cudaFree(dX); cudaFree(dX16); cudaFree(dCs); cudaFree(dY);
    cudaFree(dY2); cudaFree(dXh); cudaFree(dSinv); cudaFree(dXs16);
    return 0;
}

int cmd_testraw(const std::string & wpath, int M, int K, const std::string & xpath, int N, const std::string & ypath) {
    if (K % 256 != 0) throw std::runtime_error("K must be a multiple of 256");
    const size_t wbytes = (size_t) M * (K / 256) * 144;
    const std::vector<uint8_t> W = read_file(wpath);
    if (W.size() != wbytes) throw std::runtime_error("raw weight size mismatch");
    const std::vector<uint8_t> xb = read_file(xpath);
    if (xb.size() != (size_t) N * K * sizeof(float)) throw std::runtime_error("raw X size mismatch");
    const float * X = (const float *) xb.data();

    uint8_t * dW = nullptr;
    float * dX = nullptr, * dY = nullptr, * dSinv = nullptr, * dXs16 = nullptr;
    void * dXh = nullptr;
    ck(cudaMalloc(&dW, wbytes), "malloc W");
    ck(cudaMalloc(&dX, (size_t) N * K * sizeof(float)), "malloc X");
    ck(cudaMalloc(&dXh, (size_t) N * K * sizeof(__half)), "malloc Xh");
    ck(cudaMalloc(&dSinv, (size_t) N * (K / 256) * sizeof(float)), "malloc sinv");
    ck(cudaMalloc(&dXs16, (size_t) N * (K / 16) * sizeof(float)), "malloc xs16");
    ck(cudaMalloc(&dY, (size_t) N * M * sizeof(float)), "malloc Y");
    ck(cudaMemcpy(dW, W.data(), wbytes, cudaMemcpyHostToDevice), "copy W");
    ck(cudaMemcpy(dX, X, (size_t) N * K * sizeof(float), cudaMemcpyHostToDevice), "copy X");
    prepare_activations(dX, N, K, dXh, dSinv, dXs16);
    gemm_q4k_h2_prepared(dW, M, K, dXh, dSinv, dXs16, N, dY, false);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> Y((size_t) N * M);
    ck(cudaMemcpy(Y.data(), dY, Y.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy Y");
    write_file(ypath, Y.data(), Y.size() * sizeof(float));
    std::cout << "wrote " << ypath << " N=" << N << " M=" << M << "\n";
    return 0;
}

int cmd_embedtest(const std::string & model, const std::string & outpath) {
    GGUF g(model);
    const Tensor & t = g.need("token_embd.weight");
    if (t.type != 12 || t.nd != 2) throw std::runtime_error("token_embd.weight must be 2-D Q4_K");
    const int64_t ne0 = t.ne[0];
    const int64_t row_bytes = (ne0 / 256) * 144;
    if ((int64_t) t.nbytes != t.ne[1] * row_bytes) throw std::runtime_error("token_embd row size mismatch");
    const int ids[4] = {1, 2, 100, 200000};
    const int n = 4;
    std::vector<uint8_t> rows((size_t) n * row_bytes);
    for (int i = 0; i < n; ++i) {
        memcpy(rows.data() + (size_t) i * row_bytes, t.data + (size_t) ids[i] * row_bytes, (size_t) row_bytes);
    }
    const int row_ids[4] = {0, 1, 2, 3};
    uint8_t * d_rows = nullptr;
    int * d_ids = nullptr;
    float * d_out = nullptr;
    ck(cudaMalloc(&d_rows, rows.size()), "malloc rows");
    ck(cudaMalloc(&d_ids, n * sizeof(int)), "malloc ids");
    ck(cudaMalloc(&d_out, (size_t) n * ne0 * sizeof(float)), "malloc emb");
    ck(cudaMemcpy(d_rows, rows.data(), rows.size(), cudaMemcpyHostToDevice), "copy rows");
    ck(cudaMemcpy(d_ids, row_ids, n * sizeof(int), cudaMemcpyHostToDevice), "copy ids");
    embedding_q4k_rows(d_rows, ne0, n, d_ids, d_out);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> out((size_t) n * ne0);
    ck(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy emb");
    write_file(outpath, out.data(), out.size() * sizeof(float));
    std::cout << "wrote " << outpath << " tokens=4 ne0=" << ne0 << "\n";
    cudaFree(d_rows); cudaFree(d_ids); cudaFree(d_out);
    return 0;
}

int cmd_prefill(const std::string & model, const std::string & ids_path, int N, int max_ctx,
                int max_chunk, const std::string & out_path) {
    const auto raw = read_file(ids_path);
    if (raw.size() != (size_t) N * sizeof(int)) throw std::runtime_error("ids file size does not match N");
    std::vector<int> ids(N);
    memcpy(ids.data(), raw.data(), raw.size());
    const auto t0 = std::chrono::steady_clock::now();
    MuseEngineOptions opt;
    opt.max_ctx = max_ctx;
    opt.max_chunk = max_chunk;
    MuseEngine eng(model, opt);
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<float> logits(eng.n_vocab());
    eng.prefill(ids.data(), N, 0, true, logits.data());
    const auto t2 = std::chrono::steady_clock::now();
    write_file(out_path, logits.data(), logits.size() * sizeof(float));
    int best = 0;
    for (int i = 1; i < (int) logits.size(); ++i) if (logits[i] > logits[best]) best = i;
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double run_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::cout << "loaded layers=" << eng.n_layers() << " vocab=" << eng.n_vocab()
              << " load_ms=" << load_ms << "\n";
    std::cout << "prefill N=" << N << " ms=" << run_ms << " tps=" << (N / (run_ms * 1e-3))
              << " argmax=" << best << " logit=" << logits[best] << "\n";
    std::cout << "wrote " << out_path << "\n";
    return 0;
}

int cmd_prefillbench(const std::string & model, int N, int max_ctx, int max_chunk, int reps) {
    MuseEngineOptions opt;
    opt.max_ctx = max_ctx;
    opt.max_chunk = max_chunk;
    const auto t0 = std::chrono::steady_clock::now();
    MuseEngine eng(model, opt);
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<int> ids(N);
    uint64_t s = 12345;
    for (int i = 0; i < N; ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        ids[i] = (int) ((s >> 32) % (uint64_t) eng.n_vocab());
    }
    eng.prefill(ids.data(), N, 0, false, nullptr); // warmup
    double total = 0.0;
    for (int r = 0; r < reps; ++r) {
        const auto a = std::chrono::steady_clock::now();
        eng.prefill(ids.data(), N, 0, false, nullptr);
        const auto b = std::chrono::steady_clock::now();
        total += std::chrono::duration<double, std::milli>(b - a).count();
    }
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double avg = total / std::max(1, reps);
    std::cout << "loaded layers=" << eng.n_layers() << " vocab=" << eng.n_vocab()
              << " load_ms=" << load_ms << "\n";
    std::cout << "prefill N=" << N << " reps=" << reps << " avg_ms=" << avg
              << " tps=" << (N / (avg * 1e-3)) << "\n";
    return 0;
}

int cmd_prefillab(const std::string & model, int N, int max_ctx, int max_chunk, int reps,
                  int var_a, int var_b) {
    MuseEngineOptions opt;
    opt.max_ctx = max_ctx;
    opt.max_chunk = max_chunk;
    const auto t0 = std::chrono::steady_clock::now();
    MuseEngine eng(model, opt);
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<int> ids(N);
    uint64_t s = 12345;
    for (int i = 0; i < N; ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        ids[i] = (int) ((s >> 32) % (uint64_t) eng.n_vocab());
    }
    auto run = [&](int variant) {
        const std::string v = std::to_string(variant);
        setenv("MUSE_GEMM_VARIANT", v.c_str(), 1);
        const auto a = std::chrono::steady_clock::now();
        eng.prefill(ids.data(), N, 0, false, nullptr);
        const auto b = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    run(var_a); // warmup
    double sum_a = 0.0, sum_b = 0.0;
    for (int r = 0; r < reps; ++r) {
        const double a1 = run(var_a);
        const double b1 = run(var_b);
        const double b2 = run(var_b);
        const double a2 = run(var_a);
        sum_a += a1 + a2;
        sum_b += b1 + b2;
        std::cout << "round " << r << " A=" << var_a << ":" << a1 << "," << a2
                  << " B=" << var_b << ":" << b1 << "," << b2 << "\n";
    }
    const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const int n = 2 * reps;
    const double avg_a = sum_a / n, avg_b = sum_b / n;
    std::cout << "loaded layers=" << eng.n_layers() << " vocab=" << eng.n_vocab()
              << " load_ms=" << load_ms << "\n";
    std::cout << "ABBA N=" << N << " reps=" << reps
              << " varA=" << var_a << " avg_ms=" << avg_a << " tps=" << (N / (avg_a * 1e-3))
              << " varB=" << var_b << " avg_ms=" << avg_b << " tps=" << (N / (avg_b * 1e-3))
              << "\n";
    return 0;
}

int cmd_ppl(const std::string & model, const std::string & tokens_path, int n_ctx, int max_ctx,
            int max_chunk, int n_chunks) {
    if (n_ctx <= 0 || max_chunk <= 0 || n_chunks <= 0) throw std::runtime_error("ppl: bad args");
    if (n_ctx % max_chunk != 0 || (n_ctx / 2) % max_chunk != 0) {
        throw std::runtime_error("ppl: n_ctx and n_ctx/2 must be multiples of max_chunk");
    }
    const auto raw = read_file(tokens_path);
    const size_t n_tokens = raw.size() / sizeof(int);
    if ((size_t) n_chunks * n_ctx > n_tokens) throw std::runtime_error("ppl: not enough tokens");
    const int bos = 200000;
    const int first = n_ctx / 2;

    MuseEngineOptions opt;
    opt.max_ctx = max_ctx;
    opt.max_chunk = max_chunk;
    opt.need_all_logits = true;
    const auto t0 = std::chrono::steady_clock::now();
    MuseEngine eng(model, opt);
    const auto t1 = std::chrono::steady_clock::now();
    std::cout << "loaded layers=" << eng.n_layers() << " vocab=" << eng.n_vocab()
              << " load_ms=" << std::chrono::duration<double, std::milli>(t1 - t0).count() << "\n";

    std::vector<int> ids(n_ctx);
    double total_nll = 0.0;
    long long total_count = 0;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const size_t start = (size_t) ci * n_ctx;
        memcpy(ids.data(), raw.data() + start * sizeof(int), (size_t) n_ctx * sizeof(int));
        ids[0] = bos;
        double chunk_nll = 0.0;
        int chunk_count = 0;
        const auto c0 = std::chrono::steady_clock::now();
        for (int offset = 0; offset < n_ctx; offset += max_chunk) {
            const int n = std::min(max_chunk, n_ctx - offset);
            eng.prefill(ids.data() + offset, n, offset, false, nullptr);
            if (offset >= first) {
                const int rows = (offset + n == n_ctx) ? n - 1 : n;
                if (rows > 0) {
                    std::vector<int> targets(rows);
                    for (int j = 0; j < rows; ++j) targets[j] = ids[offset + 1 + j];
                    std::vector<float> nll(rows);
                    eng.nll_last_chunk(targets.data(), rows, nll.data());
                    for (int j = 0; j < rows; ++j) chunk_nll += nll[j];
                    chunk_count += rows;
                }
            }
        }
        total_nll += chunk_nll;
        total_count += chunk_count;
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - c0).count();
        std::cout << "[" << (ci + 1) << "] cumulative_ppl=" << std::exp(total_nll / total_count)
                  << " chunk_ppl=" << std::exp(chunk_nll / std::max(1, chunk_count))
                  << " nll_count=" << chunk_count << " ms=" << ms << "\n";
    }
    std::cout << "PPL=" << std::exp(total_nll / total_count) << " nll=" << total_nll
              << " count=" << total_count << "\n";
    return 0;
}

int cmd_membw(int mb, int reps) {
    if (mb <= 0 || reps <= 0) throw std::runtime_error("membw: bad args");
    const size_t bytes = (size_t) mb * 1024 * 1024;
    void * a = nullptr, * b = nullptr;
    cudaSetDevice(0);
    cudaMalloc(&a, bytes); cudaMalloc(&b, bytes);
    cudaMemset(a, 1, bytes); cudaDeviceSynchronize();
    cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice); cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1); ms /= reps;
    std::cout << "membw MB=" << mb << " ms=" << ms << " GBps_copy=" << (bytes / (ms * 1e-3) / 1e9) << " GBps_rw=" << (2.0 * bytes / (ms * 1e-3) / 1e9) << "\n";
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(a); cudaFree(b);
    return 0;
}

int cmd_hgemmbench(int M, int K, int N, int reps, int mode) {
    if (M <= 0 || K <= 0 || N <= 0 || reps <= 0) throw std::runtime_error("hgemmbench: bad args");
    __half * W = nullptr, * X = nullptr;
    float * Yf = nullptr;
    __half * Yh = nullptr;
    cudaSetDevice(0);
    cudaMalloc(&W, (size_t) M * K * sizeof(__half));
    cudaMalloc(&X, (size_t) N * K * sizeof(__half));
    cudaMalloc(&Yf, (size_t) N * M * sizeof(float));
    cudaMalloc(&Yh, (size_t) N * M * sizeof(__half));
    cudaMemset(W, 0, (size_t) M * K * sizeof(__half));
    cudaMemset(X, 0, (size_t) N * K * sizeof(__half));
    cublasHandle_t h; cublasCreate(&h); cublasSetStream(h, 0);
    const float alpha = 1.f, beta = 0.f;
    auto run = [&]() {
        if (mode == 0) {
            cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K,
                &alpha, W, CUDA_R_16F, K, X, CUDA_R_16F, K, &beta, Yf, CUDA_R_32F, M,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx failed " + std::to_string((int) st));
        } else {
            const __half a = __float2half(1.f), b = __float2half(0.f);
            cublasStatus_t st = cublasHgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &a, W, K, X, K, &b, Yh, M);
            if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasHgemm failed " + std::to_string((int) st));
        }
    };
    run(); cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) run();
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1); ms /= reps;
    const double gflop = 2.0 * M * K * N / 1e9;
    std::cout << "hgemm mode=" << mode << " M=" << M << " K=" << K << " N=" << N << " ms=" << ms
              << " TFLOPS=" << (gflop / (ms * 1e-3) / 1000.0) << "\n";
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cublasDestroy(h);
    cudaFree(W); cudaFree(X); cudaFree(Yf); cudaFree(Yh);
    return 0;
}

int cmd_q4gemmbench(int M, int K, int N, int reps) {
    if (M <= 0 || K <= 0 || N <= 0 || K % 256 != 0 || reps <= 0) throw std::runtime_error("q4gemmbench: bad args");
    int dev = 0;
    if (const char * e = std::getenv("MUSE_Q4BENCH_DEV")) dev = std::atoi(e);
    const unsigned char pat = (std::getenv("MUSE_Q4BENCH_PATTERN") && std::atoi(std::getenv("MUSE_Q4BENCH_PATTERN")) != 0) ? 0x3c : 0x00;
    const size_t wbytes = (size_t) M * (K / 256) * 144;
    const size_t xh_bytes = (size_t) N * K * 2;
    const size_t sinv_n = (size_t) N * (K / 256);
    const size_t xs16_n = (size_t) N * (K / 16);
    uint8_t * dW = nullptr;
    float * dX = nullptr, * dY = nullptr, * dsinv = nullptr, * dxs16 = nullptr;
    void * dxh = nullptr;
    ck(cudaSetDevice(dev), "setdev");
    cudaMalloc(&dW, wbytes);
    cudaMalloc(&dX, (size_t) N * K * sizeof(float));
    cudaMalloc(&dY, (size_t) N * M * sizeof(float));
    cudaMalloc(&dxh, xh_bytes);
    cudaMalloc(&dsinv, sinv_n * sizeof(float));
    cudaMalloc(&dxs16, xs16_n * sizeof(float));
    cudaMemset(dW, pat, wbytes);
    cudaMemset(dX, pat, (size_t) N * K * sizeof(float));
    prepare_activations(dX, N, K, dxh, dsinv, dxs16);
    gemm_q4k_h2_prepared(dW, M, K, dxh, dsinv, dxs16, N, dY, false);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r)
        gemm_q4k_h2_prepared(dW, M, K, dxh, dsinv, dxs16, N, dY, false);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1); ms /= reps;
    const double gflop = 2.0 * M * K * N / 1e9;
    std::cout << "q4gemm dev=" << dev << " pat=" << (int) pat << " M=" << M << " K=" << K << " N=" << N << " ms=" << ms
              << " TFLOPS=" << (gflop / (ms * 1e-3) / 1000.0)
              << " W_GBps=" << (wbytes / (ms * 1e-3) / 1e9) << "\n";
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(dW); cudaFree(dX); cudaFree(dY); cudaFree(dxh); cudaFree(dsinv); cudaFree(dxs16);
    return 0;
}

int cmd_gemvbench(int M, int K, int reps) {
    if (M <= 0 || K <= 0 || K % 256 != 0 || reps <= 0) throw std::runtime_error("gemvbench: bad args");
    const size_t wbytes = (size_t) M * (K / 256) * 144;
    void * dW = nullptr;
    float * dx = nullptr, * dy = nullptr;
    ck(cudaSetDevice(0), "setdev");
    ck(cudaMalloc(&dW, wbytes), "malloc W");
    ck(cudaMalloc(&dx, (size_t) K * sizeof(float)), "malloc x");
    ck(cudaMalloc(&dy, (size_t) M * sizeof(float)), "malloc y");
    ck(cudaMemset(dW, 0, wbytes), "memset W");
    ck(cudaMemset(dx, 0, (size_t) K * sizeof(float)), "memset x");
    gemv_q4k(dW, M, K, dx, dy); // warmup
    ck(cudaDeviceSynchronize(), "sync");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) gemv_q4k(dW, M, K, dx, dy);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    ms /= reps;
    std::cout << "gemv M=" << M << " K=" << K << " ms=" << ms
              << " weight_GBps=" << (wbytes / (ms * 1e-3) / 1e9) << "\n";
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(dW); cudaFree(dx); cudaFree(dy);
    return 0;
}

int cmd_specdecode(const std::string & model, const std::string & draft_path,
                   const std::string & ids_path, int n_prompt, int steps, int max_ctx,
                   int max_chunk, const std::string & out_path, int n_draft) {
    if (n_prompt <= 0 || steps <= 0 || max_chunk < 8) throw std::runtime_error("specdecode: bad args");
    const auto raw = read_file(ids_path);
    if (raw.size() < (size_t) n_prompt * sizeof(int)) throw std::runtime_error("specdecode: ids too short");
    std::vector<int> ids(n_prompt);
    memcpy(ids.data(), raw.data(), (size_t) n_prompt * sizeof(int));

    MuseEngineOptions opt;
    opt.max_ctx = max_ctx;
    opt.max_chunk = max_chunk;
    opt.decode_mode = true;
    opt.need_all_logits = true;
    opt.preload_emb_ram = true;
    opt.capture_layers = {2, 14, 26, 38, 50};
    const auto t0 = std::chrono::steady_clock::now();
    MuseEngine eng(model, opt);
    const auto t1 = std::chrono::steady_clock::now();
    DFlashDraft draft(draft_path, eng, max_ctx, max_chunk);
    const auto t2 = std::chrono::steady_clock::now();
    const int vocab = eng.n_vocab();
    std::vector<float> logits((size_t) vocab);

    std::cout << "loaded target layers=" << eng.n_layers() << " vocab=" << vocab
              << " target_ms=" << std::chrono::duration<double, std::milli>(t1 - t0).count()
              << " draft_ms=" << std::chrono::duration<double, std::milli>(t2 - t1).count() << "\n";

    const int tail = n_prompt < 2048 + 16 ? n_prompt : 2048 + 16;
    const int prefix = n_prompt - tail;
    if (prefix > 0) {
        eng.set_capture_enabled(false);
        eng.prefill(ids.data(), prefix, 0, false, nullptr);
        eng.set_capture_enabled(true);
        eng.prefill(ids.data() + prefix, tail, prefix, true, logits.data());
    } else {
        eng.prefill(ids.data(), n_prompt, 0, true, logits.data());
    }
    eng.preload_head_split();
    if (const char * f = std::getenv("MUSE_CAP_DUMP")) {
        write_file(f, eng.captured_features(),
                   (size_t) eng.captured_tokens() * eng.capture_layers_count() * 6656 * sizeof(float));
    }
    draft.inject(eng.captured_features(), eng.captured_tokens(), prefix);
    auto argmax = [](const float * v, int n) {
        int best = 0;
        for (int i = 1; i < n; ++i) if (v[i] > v[best]) best = i;
        return best;
    };
    std::vector<int> nd_phases;
    if (const char * ph = std::getenv("MUSE_SPEC_NDRAFTS")) {
        std::stringstream ss(ph);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) nd_phases.push_back(std::max(1, std::stoi(item)));
        }
    }
    const bool sweep = !nd_phases.empty();
    if (!sweep) nd_phases.push_back(n_draft);
    std::vector<int> gen;
    gen.reserve(sweep ? (size_t) steps * nd_phases.size() + 1 : (size_t) steps);
    int tok = argmax(logits.data(), vocab);
    gen.push_back(tok);
    int pos0 = n_prompt;
    const auto t3 = std::chrono::steady_clock::now();
    for (size_t pi = 0; pi < nd_phases.size(); ++pi) {
        const int phase_nd = nd_phases[pi];
        const size_t phase_start = gen.size();
        const int phase_pos0 = pos0;
        const auto phase_t0 = std::chrono::steady_clock::now();
        const size_t target = sweep ? phase_start + (size_t) steps : (size_t) steps;
        int rounds = 0, drafted = 0, accepted_total = 0;
        double ms_draft = 0.0, ms_verify = 0.0, ms_inject = 0.0;
        double ms_verify_prefill = 0.0, ms_verify_head = 0.0;
        while (gen.size() < target) {
            std::vector<int> drafts;
            const auto td0 = std::chrono::steady_clock::now();
            draft.draft_greedy(tok, pos0, phase_nd, drafts);
            ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            const int n_verify = 1 + (int) drafts.size();
            if (pos0 + n_verify > max_ctx) break;
            std::vector<int> batch(n_verify);
            batch[0] = tok;
            for (int i = 0; i < (int) drafts.size(); ++i) batch[1 + i] = drafts[i];
            const auto tv0 = std::chrono::steady_clock::now();
            eng.prefill(batch.data(), n_verify, pos0, false, nullptr);
            const auto tv1 = std::chrono::steady_clock::now();
            const int rows = n_verify;
            std::vector<int> pred_ids(rows);
            // Pre-inject all verify rows: unaccepted rows are overwritten by the next
            // 16-token draft block, so injection overlaps with the target head argmax.
            std::exception_ptr inject_ep, verify_ep;
            double inject_ms = 0.0;
            const float * verify_feats = eng.captured_features();
            std::thread inject_thread([&]() {
                const auto tj0 = std::chrono::steady_clock::now();
                try {
                    draft.inject(verify_feats, n_verify, pos0);
                } catch (...) {
                    inject_ep = std::current_exception();
                }
                inject_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - tj0).count();
            });
            try {
                eng.verify_argmax_last_chunk(rows, pred_ids.data());
            } catch (...) {
                verify_ep = std::current_exception();
            }
            inject_thread.join();
            if (inject_ep) std::rethrow_exception(inject_ep);
            if (verify_ep) std::rethrow_exception(verify_ep);
            const auto tv2 = std::chrono::steady_clock::now();
            ms_inject += inject_ms;
            ms_verify_prefill += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            ms_verify_head += std::chrono::duration<double, std::milli>(tv2 - tv1).count();
            ms_verify += std::chrono::duration<double, std::milli>(tv2 - tv0).count();
            int accepted = 0;
            bool mismatch = false;
            int correction = -1;
            for (int i = 0; i < (int) drafts.size(); ++i) {
                const int pred = pred_ids[i];
                if (pred == drafts[i]) {
                    ++accepted;
                } else {
                    correction = pred;
                    mismatch = true;
                    break;
                }
            }
            if (!mismatch) {
                correction = pred_ids[drafts.size()];
            }
            if (std::getenv("MUSE_SPEC_DEBUG")) {
                std::cerr << "round " << rounds << " pos0=" << pos0 << " anchor=" << tok << " drafts=";
                for (int z : drafts) std::cerr << z << ",";
                std::cerr << " accepted=" << accepted << " correction=" << correction << "\n";
            }
            for (int i = 0; i < accepted && gen.size() < target; ++i) gen.push_back(drafts[i]);
            if (gen.size() < target) gen.push_back(correction);
            ++rounds;
            drafted += (int) drafts.size();
            accepted_total += accepted;
            pos0 += accepted + 1;
            tok = correction;
        }
        const auto t4 = std::chrono::steady_clock::now();
        const double phase_ms = std::chrono::duration<double, std::milli>(t4 - phase_t0).count();
        const size_t phase_tokens = gen.size() - phase_start;
        if (sweep) {
            std::cout << "specsweep phase=" << pi << " n_draft=" << phase_nd << " pos0_start="
                      << phase_pos0 << " phase_tokens=" << phase_tokens
                      << " rounds=" << rounds << " drafted=" << drafted << " accepted=" << accepted_total
                      << " ms=" << phase_ms << " tps=" << (phase_tokens / (phase_ms * 1e-3))
                      << " ms_draft=" << ms_draft << " ms_verify=" << ms_verify
                      << " ms_inject=" << ms_inject
                      << " ms_verify_prefill=" << ms_verify_prefill
                      << " ms_verify_head=" << ms_verify_head << "\n";
        } else {
            std::cout << "specdecode n_prompt=" << n_prompt << " steps=" << gen.size() << " rounds=" << rounds
                      << " drafted=" << drafted << " accepted=" << accepted_total
                      << " ms=" << phase_ms << " tps=" << (gen.size() / (phase_ms * 1e-3))
                      << " ms_draft=" << ms_draft << " ms_verify=" << ms_verify
                      << " ms_inject=" << ms_inject
                      << " ms_verify_prefill=" << ms_verify_prefill
                      << " ms_verify_head=" << ms_verify_head << "\n";
        }
    }
    const auto t4 = std::chrono::steady_clock::now();
    write_file(out_path, gen.data(), gen.size() * sizeof(int));
    const double ms = std::chrono::duration<double, std::milli>(t4 - t3).count();
    if (sweep) {
        std::cout << "specsweep_total n_prompt=" << n_prompt << " steps=" << gen.size()
                  << " ms=" << ms << " tps=" << (gen.size() / (ms * 1e-3)) << "\n";
    }
    return 0;
}

int cmd_capture(const std::string & model, const std::string & ids_path, int n_prompt, int max_ctx,
                int max_chunk, const std::string & out_path) {
    if (n_prompt <= 0 || max_chunk <= 0) throw std::runtime_error("capture: bad args");
    const auto raw = read_file(ids_path);
    if (raw.size() < (size_t) n_prompt * sizeof(int)) throw std::runtime_error("capture: ids too short");
    std::vector<int> ids(n_prompt);
    memcpy(ids.data(), raw.data(), (size_t) n_prompt * sizeof(int));
    MuseEngineOptions opt;
    opt.max_ctx = max_ctx;
    opt.max_chunk = max_chunk;
    opt.decode_mode = true;
    opt.capture_layers = {2, 14, 26, 38, 50};
    MuseEngine eng(model, opt);
    eng.prefill(ids.data(), n_prompt, 0, false, nullptr);
    write_file(out_path, eng.captured_features(),
               (size_t) eng.captured_tokens() * eng.capture_layers_count() * 6656 * sizeof(float));
    std::cout << "captured tokens=" << eng.captured_tokens() << " layers=" << eng.capture_layers_count()
              << " out=" << out_path << "\n";
    return 0;
}

int cmd_decode(const std::string & model, const std::string & ids_path, int n_prompt, int steps,
                int max_ctx, int max_chunk, const std::string & out_path) {
    if (n_prompt <= 0 || steps <= 0 || max_chunk <= 0) throw std::runtime_error("decode: bad args");
    const auto raw = read_file(ids_path);
    if (raw.size() < (size_t) n_prompt * sizeof(int)) throw std::runtime_error("decode: ids too short");
    std::vector<int> ids(n_prompt);
    memcpy(ids.data(), raw.data(), (size_t) n_prompt * sizeof(int));

    MuseEngineOptions opt;
    opt.max_ctx = max_ctx;
    opt.max_chunk = max_chunk;
    opt.decode_mode = true;
    const auto t0 = std::chrono::steady_clock::now();
    MuseEngine eng(model, opt);
    const auto t1 = std::chrono::steady_clock::now();
    const int vocab = eng.n_vocab();
    std::vector<float> logits((size_t) vocab);
    std::cout << "loaded layers=" << eng.n_layers() << " vocab=" << vocab
              << " load_ms=" << std::chrono::duration<double, std::milli>(t1 - t0).count() << "\n";

    eng.prefill(ids.data(), n_prompt, 0, true, logits.data());
    const auto t2 = std::chrono::steady_clock::now();
    auto argmax = [](const std::vector<float> & v) {
        int best = 0;
        for (int i = 1; i < (int) v.size(); ++i) if (v[i] > v[best]) best = i;
        return best;
    };
    std::vector<int> gen;
    gen.reserve(steps);
    int tok = argmax(logits);
    int pos = n_prompt;
    for (int i = 0; i < steps; ++i) {
        gen.push_back(tok);
        if (i + 1 < steps) {
            eng.prefill(&tok, 1, pos, true, logits.data());
            ++pos;
            tok = argmax(logits);
        }
    }
    const auto t3 = std::chrono::steady_clock::now();
    write_file(out_path, gen.data(), gen.size() * sizeof(int));
    const double ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    std::cout << "decode n_prompt=" << n_prompt << " steps=" << steps << " ms=" << ms
              << " tps=" << (steps / (ms * 1e-3)) << " first=" << gen[0] << " last=" << gen.back() << "\n";
    return 0;
}

int cmd_logitsall(const std::string & model, const std::string & ids_path, int N, int max_ctx,
                  int max_chunk, const std::string & out_path) {
    if (N <= 0 || max_chunk <= 0) throw std::runtime_error("logitsall: bad args");
    const auto raw = read_file(ids_path);
    if (raw.size() < (size_t) N * sizeof(int)) throw std::runtime_error("logitsall: ids too short");
    std::vector<int> ids(N);
    memcpy(ids.data(), raw.data(), (size_t) N * sizeof(int));
    MuseEngineOptions opt;
    opt.max_ctx = max_ctx;
    opt.max_chunk = max_chunk;
    opt.need_all_logits = true;
    MuseEngine eng(model, opt);
    eng.prefill(ids.data(), N, 0, false, nullptr);
    const int nrows = N % max_chunk ? N % max_chunk : max_chunk;
    std::vector<float> logits((size_t) nrows * eng.n_vocab());
    eng.logits_last_chunk(nrows, logits.data());
    std::ofstream f(out_path, std::ios::binary);
    f.write((const char *) logits.data(), (std::streamsize) logits.size() * sizeof(float));
    f.close();
    std::cout << "rows=" << nrows << " vocab=" << eng.n_vocab() << " out=" << out_path << "\n";
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc >= 2 && std::string(argv[1]) == "hgemmbench") {
            if (argc != 7) throw std::runtime_error("hgemmbench needs M K N reps mode");
            return cmd_hgemmbench(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]), std::stoi(argv[6]));
        }
        if (argc >= 2 && std::string(argv[1]) == "q4gemmbench") {
            if (argc != 6) throw std::runtime_error("q4gemmbench needs M K N reps");
            return cmd_q4gemmbench(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]));
        }
        if (argc >= 2 && std::string(argv[1]) == "membw") {
            if (argc != 4) throw std::runtime_error("membw needs MB reps");
            return cmd_membw(std::stoi(argv[2]), std::stoi(argv[3]));
        }
        if (argc >= 2 && std::string(argv[1]) == "gemvbench") {
            if (argc != 5) throw std::runtime_error("gemvbench needs M K reps");
            return cmd_gemvbench(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]));
        }
        if (argc >= 2 && std::string(argv[1]) == "optest") {
            return muse::ops_selftest();
        }
        if (argc >= 2 && std::string(argv[1]) == "attntest") {
            return muse::attn_selftest();
        }
        if (argc >= 2 && std::string(argv[1]) == "attnbench") {
            if (argc != 11) {
                throw std::runtime_error("attnbench needs N P window is_swa nq nkv reps gqa btq");
            }
            return cmd_attnbench(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]),
                                 std::stoi(argv[5]), std::stoi(argv[6]), std::stoi(argv[7]),
                                 std::stoi(argv[8]), std::stoi(argv[9]), std::stoi(argv[10]));
        }
        if (argc >= 2 && std::string(argv[1]) == "testraw") {
            if (argc != 8) throw std::runtime_error("testraw needs w.bin M K x.bin N y.bin");
            return cmd_testraw(argv[2], std::stoi(argv[3]), std::stoi(argv[4]), argv[5],
                               std::stoi(argv[6]), argv[7]);
        }
        if (argc >= 2 && std::string(argv[1]) == "embedtest") {
            if (argc != 4) throw std::runtime_error("embedtest needs model.gguf out.bin");
            return cmd_embedtest(argv[2], argv[3]);
        }
        if (argc >= 2 && std::string(argv[1]) == "prefill") {
            if (argc != 8) throw std::runtime_error("prefill needs model ids.bin N max_ctx max_chunk logits.bin");
            return cmd_prefill(argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]),
                               std::stoi(argv[6]), argv[7]);
        }
        if (argc >= 2 && std::string(argv[1]) == "prefillbench") {
            if (argc != 7) throw std::runtime_error("prefillbench needs model N max_ctx max_chunk reps");
            return cmd_prefillbench(argv[2], std::stoi(argv[3]), std::stoi(argv[4]),
                                    std::stoi(argv[5]), std::stoi(argv[6]));
        }
        if (argc >= 2 && std::string(argv[1]) == "prefillab") {
            if (argc != 9) throw std::runtime_error("prefillab needs model N max_ctx max_chunk reps varA varB");
            return cmd_prefillab(argv[2], std::stoi(argv[3]), std::stoi(argv[4]),
                                 std::stoi(argv[5]), std::stoi(argv[6]), std::stoi(argv[7]),
                                 std::stoi(argv[8]));
        }
        if (argc >= 2 && std::string(argv[1]) == "ppl") {
            if (argc != 8) throw std::runtime_error("ppl needs model tokens.bin n_ctx max_ctx max_chunk n_chunks");
            return cmd_ppl(argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]),
                           std::stoi(argv[6]), std::stoi(argv[7]));
        }
        if (argc >= 2 && std::string(argv[1]) == "serve") {
            if (argc != 7) throw std::runtime_error("serve needs model drafter max_ctx max_chunk n_draft");
            return serve_loop(argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]), std::stoi(argv[6]));
        }
        if (argc >= 2 && std::string(argv[1]) == "specdecode") {
            if (argc != 11) throw std::runtime_error("specdecode needs model drafter ids.bin n_prompt steps max_ctx max_chunk out.bin n_draft");
            return cmd_specdecode(argv[2], argv[3], argv[4], std::stoi(argv[5]), std::stoi(argv[6]),
                                  std::stoi(argv[7]), std::stoi(argv[8]), argv[9], std::stoi(argv[10]));
        }
        if (argc >= 2 && std::string(argv[1]) == "capture") {
            if (argc != 8) throw std::runtime_error("capture needs model ids.bin n_prompt max_ctx max_chunk out.bin");
            return cmd_capture(argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]),
                               std::stoi(argv[6]), argv[7]);
        }
        if (argc >= 2 && std::string(argv[1]) == "decode") {
            if (argc != 9) throw std::runtime_error("decode needs model ids.bin n_prompt steps max_ctx max_chunk out.bin");
            return cmd_decode(argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]),
                              std::stoi(argv[6]), std::stoi(argv[7]), argv[8]);
        }
        if (argc >= 2 && std::string(argv[1]) == "logitsall") {
            if (argc != 8) throw std::runtime_error("logitsall needs model ids.bin N max_ctx max_chunk out.bin");
            return cmd_logitsall(argv[2], argv[3], std::stoi(argv[4]), std::stoi(argv[5]),
                                 std::stoi(argv[6]), argv[7]);
        }
        if (argc < 3) {
            std::cerr << "usage:\n"
                      << "  muse_probe <model.gguf> probe\n"
                      << "  muse_probe <model.gguf> bench <tensor> <N> [reps]\n"
                      << "  muse_probe testraw <w.bin> <M> <K> <x.bin> <N> <y.bin>\n"
                      << "  muse_probe prefill <model.gguf> <ids.bin> <N> <max_ctx> <max_chunk> <logits.bin>\n"
                      << "  muse_probe prefillbench <model.gguf> <N> <max_ctx> <max_chunk> <reps>\n";
            return 2;
        }
        const std::string mode = argv[2];
        if (mode == "probe") return cmd_probe(argv[1]);
        if (mode == "bench") {
            if (argc < 5) throw std::runtime_error("bench needs tensor and N");
            return cmd_bench(argv[1], argv[3], std::stoi(argv[4]), argc > 5 ? std::stoi(argv[5]) : 5);
        }
        if (mode == "foldbench") {
            if (argc < 5) throw std::runtime_error("foldbench needs tensor and N");
            return cmd_foldbench(argv[1], argv[3], std::stoi(argv[4]), argc > 5 ? std::stoi(argv[5]) : 5);
        }
        throw std::runtime_error("unknown mode " + mode);
    } catch (const std::exception & e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
