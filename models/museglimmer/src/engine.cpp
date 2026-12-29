// Project Muse: full dense prefill engine (own loader, layer split, kernels).
#include "engine.h"
#include "attn.h"
#include "gguf.h"
#include "gemm_f32.h"
#include "ops.h"
#include "prefill_gemm.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <iostream>
#include <exception>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct ThreadJoinGuard {
    std::thread & t;
    explicit ThreadJoinGuard(std::thread & tt) : t(tt) {}
    ~ThreadJoinGuard() { if (t.joinable()) t.join(); }
};

struct Alloc {
    void * ptr;
    int dev;
};

struct Workspace {
    float * x = nullptr, * norm = nullptr;
    float * q = nullptr, * k = nullptr, * v = nullptr, * gate = nullptr;
    float * qkvg = nullptr;
    float * attn = nullptr, * gated = nullptr;
    float * wo = nullptr, * post = nullptr, * ffn_inp = nullptr, * ffn_norm = nullptr;
    float * ffn_gate = nullptr, * ffn_up = nullptr, * glu = nullptr, * ffn_down = nullptr, * post_ffn = nullptr;
    float * ffn_gu = nullptr;
    void * xh = nullptr;
    float * sinv = nullptr, * xs16 = nullptr;
    float * wf32 = nullptr;
    void * whalf = nullptr, * xfold = nullptr;
    float * csfold = nullptr;
    float * last = nullptr, * logits = nullptr;
    float * logits_all = nullptr, * nll = nullptr;
    float * head_in = nullptr;
    float * cap = nullptr;
    int * ids = nullptr, * targets = nullptr;
};

struct LayerDev {
    int device = 0;
    bool is_swa = false;
    const uint8_t * wq = nullptr, * wk = nullptr, * wv = nullptr, * wgate = nullptr, * wo = nullptr;
    const uint8_t * wffn_gate = nullptr, * wffn_up = nullptr, * wffn_down = nullptr;
    void * hc_qkvg = nullptr, * hc_wo = nullptr, * hc_ffn = nullptr, * hc_down = nullptr;
    const float * attn_norm = nullptr, * attn_post_norm = nullptr;
    const float * ffn_norm = nullptr, * ffn_post_norm = nullptr;
    const float * q_norm = nullptr, * k_norm = nullptr;
    muse::KVCacheView kv;
};

} // namespace

struct MuseEngine::Impl {
    muse::GGUF gguf;
    MuseEngineOptions opt;
    int n_layers = 0, H = 0, FFN = 0, n_head = 0, n_kv = 0, head_dim = 0, window = 0, n_vocab = 0;
    int q_dim = 0, kv_dim = 0, split = 0;
    float eps = 1e-5f, freq_base = 500000.f, logit_scale = 0.f, softcap = 0.f;
    std::vector<int> swa_pattern;
    std::vector<int> cap_layers;
    std::vector<int> cap_slot;
    std::vector<float> cap_host;
    std::vector<float> hidden_host;
    int hidden_rows = 0;
    int cap_tokens = 0;
    bool capture_enabled = true;
    std::vector<LayerDev> layers;
    std::vector<Alloc> allocs;
    std::mutex alloc_mu;
    Workspace ws[2];
    float * h_stage[2] = {nullptr, nullptr};
    const uint8_t * d_emb = nullptr, * d_out = nullptr;
    const uint8_t * emb_host = nullptr;
    std::vector<uint8_t> emb_ram;
    uint8_t * emb_rows_dev = nullptr;
    int emb_row_bytes = 0;
    std::vector<uint8_t> emb_gather;
    std::vector<int> emb_rids;
    bool head_loaded = false;
    const float * d_out_norm = nullptr;
    bool dump = false;
    std::string dump_dir;
    bool precise = false;
    bool fold_mode = true;
    bool decode_mode = false;
    bool opt_fused_norm = false, opt_fused_gated = false, opt_fused_swiglu = false, opt_fused_post = false;
    bool opt_fused_chain = false, opt_fused_attnfwht = false;
    bool skip_optional = false;
    bool weight_cache_ready = false;
    int last_chunk_n = 0;
    int * topk_ids_dev[2] = {nullptr, nullptr};
    float * topk_vals_dev[2] = {nullptr, nullptr};
    const uint8_t * d_out0 = nullptr;
    int head_m0 = 0, head_m1 = 0;
    struct AsyncState {
        bool init = false;
        int rows_cap = 0;
        int cursor = 0;
        cudaStream_t copy_stream[2] = {nullptr, nullptr};
        cudaEvent_t ev[3][2] = {};
        uint8_t * stage[3][2] = {};
    };
    AsyncState async_state;
    struct SwCache {
        int slots = 0;
        size_t dev_bytes[2] = {0, 0};
        std::vector<uint8_t *> buf[2];
    };
    SwCache sw_cache;

    Impl(const std::string & path, const MuseEngineOptions & o) : gguf(path), opt(o) {
        if (opt.max_ctx <= 0 || opt.max_chunk <= 0) throw std::runtime_error("engine: bad max_ctx/max_chunk");
        if (const char * e = std::getenv("MUSE_GEMM_PRECISE"); e && std::atoi(e) != 0) precise = true;
        decode_mode = opt.decode_mode;
        if (decode_mode) {
            fold_mode = false;
            precise = false;
            opt_fused_norm = opt_fused_gated = opt_fused_swiglu = false;
            opt_fused_post = opt_fused_chain = opt_fused_attnfwht = false;
            skip_optional = false;
        }
        if (const char * e = std::getenv("MUSE_DECODE_PRECISE"); e && std::atoi(e) != 0) {
            precise = true;
        }
        if (const char * d = std::getenv("MUSE_DUMP_DIR"); d && *d) {
            dump = true;
            dump_dir = d;
            std::filesystem::create_directories(dump_dir);
        }
        int ndev = 0;
        ck(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
        if (ndev < 2) throw std::runtime_error("engine: needs two CUDA devices");

        const std::string * arch = gguf.get_str("general.architecture");
        if (!arch || *arch != "muse-glimmer") throw std::runtime_error("engine: not a muse-glimmer model");

        n_layers = (int) gguf.get_int("muse-glimmer.block_count");
        H = (int) gguf.get_int("muse-glimmer.embedding_length");
        FFN = (int) gguf.get_int("muse-glimmer.feed_forward_length");
        n_head = (int) gguf.get_int("muse-glimmer.attention.head_count");
        n_kv = (int) gguf.get_int("muse-glimmer.attention.head_count_kv");
        head_dim = (int) gguf.get_int("muse-glimmer.attention.key_length");
        const int vdim = (int) gguf.get_int("muse-glimmer.attention.value_length");
        window = (int) gguf.get_int("muse-glimmer.attention.sliding_window");
        eps = (float) gguf.get_float("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5);
        freq_base = (float) gguf.get_float("muse-glimmer.rope.freq_base", 500000.0);
        logit_scale = (float) gguf.get_float("muse-glimmer.logit_scale", 0.1961161345);
        softcap = (float) gguf.get_float("muse-glimmer.final_logit_softcapping", 20.0);

        if (vdim != head_dim || head_dim != 128) throw std::runtime_error("engine: unsupported head geometry");
        if (n_head <= 0 || n_kv <= 0 || n_head % n_kv != 0) throw std::runtime_error("engine: bad GQA geometry");
        q_dim = n_head * head_dim;
        kv_dim = n_kv * head_dim;
        n_vocab = (int) gguf.need("output.weight").ne[1];
        split = n_layers / 2;
        if (const char * e = std::getenv("MUSE_GEMM_FOLD"); e && std::atoi(e) == 0) fold_mode = false;
        if (!decode_mode) {
            opt_fused_norm = fold_mode && !precise && H <= 8192;
            opt_fused_gated = fold_mode && !precise && q_dim <= 4096;
            opt_fused_swiglu = fold_mode && !precise && FFN <= 20480;
            opt_fused_post = H <= 8192;
            opt_fused_chain = fold_mode && !precise && !dump && opt_fused_norm && opt_fused_post &&
                              opt_fused_gated && opt_fused_swiglu && H <= 8192 && FFN <= 20480 &&
                              q_dim <= 4096;
            opt_fused_attnfwht = fold_mode && !precise && !dump && opt_fused_gated &&
                                 q_dim <= 4096 && q_dim % 64 == 0;
        }
        if (const char * e = std::getenv("MUSE_FUSED_CHAIN")) {
            if (std::atoi(e) == 0) opt_fused_chain = false;
        }
        if (const char * e = std::getenv("MUSE_FUSED_ATTNFWHT")) {
            if (std::atoi(e) == 0) opt_fused_attnfwht = false;
        }
        skip_optional = !decode_mode && fold_mode && !precise && !dump && opt_fused_norm && opt_fused_gated &&
                        opt_fused_swiglu && opt_fused_post;

        cap_layers = opt.capture_layers;
        cap_slot.assign(n_layers, -1);
        for (int i = 0; i < (int) cap_layers.size(); ++i) {
            const int il = cap_layers[i];
            if (il < 0 || il >= n_layers) throw std::runtime_error("engine: bad capture layer");
            cap_slot[il] = i;
        }
        const auto * pat = gguf.kv("muse-glimmer.attention.sliding_window_pattern");
        if (!pat) throw std::runtime_error("engine: missing sliding window pattern");
        const auto pat_ints = pat->as_ints();
        if ((int) pat_ints.size() != n_layers) throw std::runtime_error("engine: bad SWA pattern length");
        swa_pattern.resize(n_layers);
        for (int i = 0; i < n_layers; ++i) swa_pattern[i] = (int) pat_ints[i];

        alloc_workspace(0, false);
        alloc_workspace(1, true);
        for (int s = 0; s < 2; ++s) {
            ck(cudaHostAlloc((void **) &h_stage[s], (size_t) opt.max_chunk * H * sizeof(float),
                             cudaHostAllocDefault), "host alloc");
        }

        std::thread emb_thread;
        std::exception_ptr emb_ep;
        bool emb_ram_enabled = opt.preload_emb_ram;
        if (const char * e = std::getenv("MUSE_EMB_RAM")) emb_ram_enabled = std::atoi(e) != 0;
        {
            const muse::Tensor & te = gguf.need("token_embd.weight");
            if (te.type != 12) throw std::runtime_error("engine: expected Q4_K token_embd");
            emb_host = te.data;
            if (emb_ram_enabled) {
                emb_thread = std::thread([&]() {
                    try {
                        emb_ram.resize(te.nbytes);
                        std::memcpy(emb_ram.data(), te.data, te.nbytes);
                    } catch (...) { emb_ep = std::current_exception(); }
                });
            } else {
                const long pg = sysconf(_SC_PAGESIZE);
                const uintptr_t a = (uintptr_t) te.data;
                const uintptr_t b = (uintptr_t) te.data + te.nbytes;
                const uintptr_t lo = a & ~(uintptr_t) (pg - 1);
                const uintptr_t hi = (b + (uintptr_t) pg - 1) & ~(uintptr_t) (pg - 1);
                if (pg > 0) ::madvise((void *) lo, (size_t) (hi - lo), MADV_RANDOM);
            }
            emb_row_bytes = (int) ((size_t) (H / 256) * 144);
            emb_rows_dev = (uint8_t *) alloc_bytes((size_t) opt.max_chunk * emb_row_bytes, 0);
            emb_gather.resize((size_t) opt.max_chunk * emb_row_bytes);
            emb_rids.resize(opt.max_chunk);
        }
        ThreadJoinGuard emb_guard(emb_thread);
        layers.resize(n_layers);
        for (int il = 0; il < n_layers; ++il) {
            layers[il].device = il < split ? 0 : 1;
            layers[il].is_swa = swa_pattern[il] != 0;
        }
        std::exception_ptr ep[2];
        auto load_device = [&](int dev) {
            try {
                cudaSetDevice(dev);
                if (dev == 1) {
                    d_out_norm = load_f32("output_norm.weight", 1);
                }
                for (int il = (dev == 0 ? 0 : split); il < (dev == 0 ? split : n_layers); ++il) {
                    LayerDev & L = layers[il];
                const std::string p = "blk." + std::to_string(il) + ".";
                {
                    const muse::Tensor & tq = gguf.need(p + "attn_q.weight");
                    const muse::Tensor & tk = gguf.need(p + "attn_k.weight");
                    const muse::Tensor & tv = gguf.need(p + "attn_v.weight");
                    const muse::Tensor & tg = gguf.need(p + "attn_gate.weight");
                    if (tq.type != 12 || tk.type != 12 || tv.type != 12 || tg.type != 12) {
                        throw std::runtime_error("engine: expected Q4_K qkvg tensor");
                    }
                    const size_t row_bytes = (size_t) (H / 256) * 144;
                    if (H % 256 != 0 || tq.nbytes != (size_t) q_dim * row_bytes ||
                        tk.nbytes != (size_t) kv_dim * row_bytes ||
                        tv.nbytes != (size_t) kv_dim * row_bytes ||
                        tg.nbytes != (size_t) q_dim * row_bytes) {
                        throw std::runtime_error("engine: bad qkvg tensor shape");
                    }
                    const size_t total = tq.nbytes + tk.nbytes + tv.nbytes + tg.nbytes;
                    cudaSetDevice(L.device);
                    void * d = nullptr;
                    ck(cudaMalloc(&d, total), "malloc qkvg");
                    {
                        std::lock_guard<std::mutex> lk(alloc_mu);
                        allocs.push_back({d, L.device});
                    }
                    uint8_t * ptr = (uint8_t *) d;
                    ck(cudaMemcpy(ptr, tq.data, tq.nbytes, cudaMemcpyHostToDevice), "copy attn_q");
                    L.wq = ptr;
                    ptr += tq.nbytes;
                    ck(cudaMemcpy(ptr, tk.data, tk.nbytes, cudaMemcpyHostToDevice), "copy attn_k");
                    L.wk = ptr;
                    ptr += tk.nbytes;
                    ck(cudaMemcpy(ptr, tv.data, tv.nbytes, cudaMemcpyHostToDevice), "copy attn_v");
                    L.wv = ptr;
                    ptr += tv.nbytes;
                    ck(cudaMemcpy(ptr, tg.data, tg.nbytes, cudaMemcpyHostToDevice), "copy attn_gate");
                    L.wgate = ptr;
                }
                L.wo = load_q4(p + "attn_output.weight", L.device);
                {
                    const muse::Tensor & tfg = gguf.need(p + "ffn_gate.weight");
                    const muse::Tensor & tfu = gguf.need(p + "ffn_up.weight");
                    if (tfg.type != 12 || tfu.type != 12) {
                        throw std::runtime_error("engine: expected Q4_K ffn gate/up");
                    }
                    const size_t row_bytes = (size_t) (H / 256) * 144;
                    if (tfg.nbytes != (size_t) FFN * row_bytes ||
                        tfu.nbytes != (size_t) FFN * row_bytes) {
                        throw std::runtime_error("engine: bad ffn gate/up shape");
                    }
                    cudaSetDevice(L.device);
                    void * d = nullptr;
                    ck(cudaMalloc(&d, tfg.nbytes + tfu.nbytes), "malloc ffn gate/up");
                    {
                        std::lock_guard<std::mutex> lk(alloc_mu);
                        allocs.push_back({d, L.device});
                    }
                    uint8_t * ptr = (uint8_t *) d;
                    ck(cudaMemcpy(ptr, tfg.data, tfg.nbytes, cudaMemcpyHostToDevice), "copy ffn_gate");
                    L.wffn_gate = ptr;
                    ptr += tfg.nbytes;
                    ck(cudaMemcpy(ptr, tfu.data, tfu.nbytes, cudaMemcpyHostToDevice), "copy ffn_up");
                    L.wffn_up = ptr;
                }
                L.wffn_down = load_q4(p + "ffn_down.weight", L.device);
                L.attn_norm = load_f32(p + "attn_norm.weight", L.device);
                L.attn_post_norm = load_f32(p + "post_attention_norm.weight", L.device);
                L.ffn_norm = load_f32(p + "ffn_norm.weight", L.device);
                L.ffn_post_norm = load_f32(p + "post_ffw_norm.weight", L.device);
                L.q_norm = load_f32(p + "attn_q_norm.weight", L.device);
                L.k_norm = load_f32(p + "attn_k_norm.weight", L.device);

                L.kv.n_kv_heads = n_kv;
                L.kv.head_dim = head_dim;
                L.kv.is_swa = L.is_swa;
                L.kv.capacity = L.is_swa ? window + opt.max_chunk : opt.max_ctx;
                const size_t bytes = (size_t) L.kv.capacity * n_kv * (head_dim / 32) * 34;
                L.kv.k = (uint8_t *) alloc_bytes(bytes, L.device);
                L.kv.v = (uint8_t *) alloc_bytes(bytes, L.device);
                }
                ck(cudaDeviceSynchronize(), "load device sync");
            } catch (...) {
                ep[dev] = std::current_exception();
            }
        };
        std::thread t0(load_device, 0);
        std::thread t1(load_device, 1);
        t0.join();
        t1.join();
        if (ep[0]) std::rethrow_exception(ep[0]);
        if (ep[1]) std::rethrow_exception(ep[1]);
        if (emb_thread.joinable()) emb_thread.join();
        if (emb_ep) {
            std::fprintf(stderr, "engine: embedding RAM preload failed; using mmap\n");
            emb_host = gguf.need("token_embd.weight").data;
        } else if (!emb_ram.empty()) {
            emb_host = emb_ram.data();
        }

        if (!decode_mode) setup_weight_cache();
    }

    void setup_weight_cache() {
        const char * e = std::getenv("MUSE_WEIGHT_CACHE");
        if (e && std::atoi(e) == 0) return;
        if (weight_cache_ready) return;
        weight_cache_ready = true;
        const size_t qkvg_bytes = (size_t) (2 * q_dim + 2 * kv_dim) * H * 2;
        const size_t wo_bytes = (size_t) H * q_dim * 2;
        const size_t ffn_bytes = (size_t) 2 * FFN * H * 2;
        const size_t down_bytes = (size_t) H * FFN * 2;
        const size_t per_layer = qkvg_bytes + wo_bytes + ffn_bytes + down_bytes;
        size_t free_mem[2] = {0, 0};
        for (int s = 0; s < 2; ++s) {
            cudaSetDevice(s);
            size_t total = 0;
            ck(cudaMemGetInfo(&free_mem[s], &total), "weight cache meminfo");
        }
        bool free_q4 = fold_mode && !precise;
        if (const char * f = std::getenv("MUSE_WEIGHT_CACHE_FREE")) {
            if (std::atoi(f) == 0) free_q4 = false;
        }
        if (!free_q4) {
            const size_t reserve = 300ull * 1024 * 1024;
            int fit[2] = {0, 0};
            int dev_layers[2] = {0, 0};
            for (int s = 0; s < 2; ++s) {
                for (const auto & L : layers) if (L.device == s) ++dev_layers[s];
                fit[s] = free_mem[s] > reserve ? (int) ((free_mem[s] - reserve) / per_layer) : 0;
                if (fit[s] > dev_layers[s]) fit[s] = dev_layers[s];
            }
            int k[2] = {fit[0], fit[1]};
            if (const char * m = std::getenv("MUSE_WEIGHT_CACHE_MAX")) {
                const int lim = std::atoi(m);
                if (lim < k[0]) k[0] = lim;
                if (lim < k[1]) k[1] = lim;
            }
            if (k[0] <= 0 && k[1] <= 0) return;
            int cached[2] = {0, 0};
            for (int il = 0; il < n_layers; ++il) {
                LayerDev & L = layers[il];
                const int d = L.device;
                if (cached[d] >= k[d]) continue;
                cudaSetDevice(d);
                void * buf = nullptr;
                ck(cudaMalloc(&buf, per_layer), "malloc weight cache");
                allocs.push_back({buf, d});
                uint8_t * p = (uint8_t *) buf;
                L.hc_qkvg = p; p += qkvg_bytes;
                L.hc_wo = p; p += wo_bytes;
                L.hc_ffn = p; p += ffn_bytes;
                L.hc_down = p;
                muse::dequantize_q4k_half(L.wq, 2 * q_dim + 2 * kv_dim, H, L.hc_qkvg);
                muse::dequantize_q4k_half(L.wo, H, q_dim, L.hc_wo);
                muse::dequantize_q4k_half(L.wffn_gate, 2 * FFN, H, L.hc_ffn);
                muse::dequantize_q4k_half(L.wffn_down, H, FFN, L.hc_down);
                ++cached[d];
            }
            for (int s = 0; s < 2; ++s) {
                cudaSetDevice(s);
                ck(cudaDeviceSynchronize(), "weight cache sync");
            }
            if (const char * v = std::getenv("MUSE_WEIGHT_CACHE_VERBOSE"); v && std::atoi(v) != 0) {
                std::fprintf(stderr, "weight_cache layers_per_gpu=[%d,%d] free_before=[%zu,%zu] MiB per_layer=%zu MiB\n",
                             k[0], k[1], free_mem[0] >> 20, free_mem[1] >> 20, per_layer >> 20);
            }
            return;
        }
        // With the fold path, Q4 weights of cached components are dead after dequantization:
        // release them immediately and spend the memory on more half cache.
        const size_t reserve = 128ull * 1024 * 1024;
        int full_layers[2] = {0, 0};
        int parts[2] = {0, 0};
        int cached_layers[2] = {0, 0};
        int max_layers[2] = {n_layers, n_layers};
        if (const char * m = std::getenv("MUSE_WEIGHT_CACHE_MAX")) {
            const int lim = std::max(0, std::atoi(m));
            max_layers[0] = max_layers[1] = lim;
        }
        auto try_alloc = [&](int d, size_t bytes, void ** out) -> bool {
            size_t fb = 0, total = 0;
            cudaSetDevice(d);
            ck(cudaMemGetInfo(&fb, &total), "weight cache meminfo 2");
            if (fb < bytes + reserve) return false;
            void * p = nullptr;
            cudaError_t err = cudaMalloc(&p, bytes);
            if (err != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            allocs.push_back({p, d});
            *out = p;
            return true;
        };
        for (int il = 0; il < n_layers; ++il) {
            LayerDev & L = layers[il];
            const int d = L.device;
            if (cached_layers[d] >= max_layers[d]) continue;
            cudaSetDevice(d);
            bool got[4] = {false, false, false, false};
            // Large first so a partial layer caches the most bytes.
            if (!L.hc_ffn) {
                void * p = nullptr;
                if (try_alloc(d, ffn_bytes, &p)) {
                    muse::dequantize_q4k_half(L.wffn_gate, 2 * FFN, H, p);
                    ck(cudaDeviceSynchronize(), "weight cache sync ffn");
                    L.hc_ffn = p;
                    free_owned((void *) L.wffn_gate);
                    L.wffn_gate = nullptr;
                    L.wffn_up = nullptr;
                    got[0] = true;
                    ++parts[d];
                }
            }
            if (!L.hc_down) {
                void * p = nullptr;
                if (try_alloc(d, down_bytes, &p)) {
                    muse::dequantize_q4k_half(L.wffn_down, H, FFN, p);
                    ck(cudaDeviceSynchronize(), "weight cache sync down");
                    L.hc_down = p;
                    free_owned((void *) L.wffn_down);
                    L.wffn_down = nullptr;
                    got[1] = true;
                    ++parts[d];
                }
            }
            if (!L.hc_qkvg) {
                void * p = nullptr;
                if (try_alloc(d, qkvg_bytes, &p)) {
                    muse::dequantize_q4k_half(L.wq, 2 * q_dim + 2 * kv_dim, H, p);
                    ck(cudaDeviceSynchronize(), "weight cache sync qkvg");
                    L.hc_qkvg = p;
                    free_owned((void *) L.wq);
                    L.wq = nullptr; L.wk = nullptr; L.wv = nullptr; L.wgate = nullptr;
                    got[2] = true;
                    ++parts[d];
                }
            }
            if (!L.hc_wo) {
                void * p = nullptr;
                if (try_alloc(d, wo_bytes, &p)) {
                    muse::dequantize_q4k_half(L.wo, H, q_dim, p);
                    ck(cudaDeviceSynchronize(), "weight cache sync wo");
                    L.hc_wo = p;
                    free_owned((void *) L.wo);
                    L.wo = nullptr;
                    got[3] = true;
                    ++parts[d];
                }
            }
            if (got[0] && got[1] && got[2] && got[3]) ++full_layers[d];
            ++cached_layers[d];
        }
        for (int s = 0; s < 2; ++s) {
            cudaSetDevice(s);
            ck(cudaDeviceSynchronize(), "weight cache sync");
        }
        if (const char * v = std::getenv("MUSE_WEIGHT_CACHE_VERBOSE"); v && std::atoi(v) != 0) {
            size_t free_after[2] = {0, 0};
            for (int s = 0; s < 2; ++s) {
                cudaSetDevice(s);
                size_t total = 0;
                ck(cudaMemGetInfo(&free_after[s], &total), "weight cache meminfo after");
            }
            std::fprintf(stderr, "weight_cache_free full_layers=[%d,%d] parts=[%d,%d] free_before=[%zu,%zu] free_after=[%zu,%zu] MiB per_layer=%zu MiB\n",
                         full_layers[0], full_layers[1], parts[0], parts[1],
                         free_mem[0] >> 20, free_mem[1] >> 20,
                         free_after[0] >> 20, free_after[1] >> 20, per_layer >> 20);
        }
    }

    void free_async_state() {
        if (!async_state.init) return;
        for (int s = 0; s < 2; ++s) {
            cudaSetDevice(s);
            if (async_state.copy_stream[s]) cudaStreamSynchronize(async_state.copy_stream[s]);
            for (int k = 0; k < 3; ++k) {
                if (async_state.ev[k][s]) cudaEventDestroy(async_state.ev[k][s]);
                async_state.ev[k][s] = nullptr;
                if (async_state.stage[k][s]) cudaFree(async_state.stage[k][s]);
                async_state.stage[k][s] = nullptr;
            }
            if (async_state.copy_stream[s]) cudaStreamDestroy(async_state.copy_stream[s]);
            async_state.copy_stream[s] = nullptr;
        }
        async_state.init = false;
        async_state.rows_cap = 0;
        async_state.cursor = 0;
    }

    void init_async_state(int max_rows) {
        if (async_state.init && max_rows <= async_state.rows_cap) return;
        if (async_state.init) {
            wait_state_saves();
            free_async_state();
        }
        async_state.rows_cap = max_rows;
        for (int s = 0; s < 2; ++s) {
            cudaSetDevice(s);
            ck(cudaStreamCreateWithFlags(&async_state.copy_stream[s], cudaStreamNonBlocking),
               "engine async stream");
        }
        for (int s = 0; s < 2; ++s) {
            for (int k = 0; k < 3; ++k) {
                cudaSetDevice(s);
                ck(cudaEventCreateWithFlags(&async_state.ev[k][s], cudaEventDisableTiming),
                   "engine async event");
            }
        }
        size_t dev_bytes[2] = {0, 0};
        for (const auto & L : layers) {
            if (!L.is_swa) continue;
            const size_t stride = (size_t) L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
            dev_bytes[L.device] += 2ull * (size_t) max_rows * stride;
        }
        for (int s = 0; s < 2; ++s) {
            cudaSetDevice(s);
            for (int k = 0; k < 3; ++k) {
                if (dev_bytes[s] > 0) {
                    ck(cudaMalloc(&async_state.stage[k][s], dev_bytes[s]), "engine async stage");
                }
            }
        }
        async_state.init = true;
    }

    ~Impl() {
        free_async_state();
        for (int s = 0; s < 2; ++s) {
            cudaSetDevice(s);
            for (uint8_t * p : sw_cache.buf[s]) if (p) cudaFree(p);
            sw_cache.buf[s].clear();
        }
        sw_cache.slots = 0;
        for (int s = 0; s < 2; ++s) if (h_stage[s]) cudaFreeHost(h_stage[s]);
        for (const auto & a : allocs) {
            cudaSetDevice(a.dev);
            cudaFree(a.ptr);
        }
    }

    template <typename T>
    T * alloc_dev(size_t n, int dev) {
        cudaSetDevice(dev);
        T * p = nullptr;
        ck(cudaMalloc((void **) &p, n * sizeof(T)), "cudaMalloc");
        allocs.push_back({(void *) p, dev});
        return p;
    }

    void * alloc_bytes(size_t bytes, int dev) {
        cudaSetDevice(dev);
        void * p = nullptr;
        ck(cudaMalloc(&p, bytes), "cudaMalloc");
        {
            std::lock_guard<std::mutex> lk(alloc_mu);
            allocs.push_back({p, dev});
        }
        return p;
    }

    void free_owned(void * p) {
        for (size_t i = 0; i < allocs.size(); ++i) {
            if (allocs[i].ptr == p) {
                cudaSetDevice(allocs[i].dev);
                ck(cudaFree(p), "free weight");
                allocs[i] = allocs.back();
                allocs.pop_back();
                return;
            }
        }
    }

    void alloc_workspace(int dev, bool with_head) {
        Workspace & w = ws[dev];
        const size_t mc = (size_t) opt.max_chunk;
        const size_t mh = mc > 32 ? mc : 32;
        const size_t nH = mc * H;
        const size_t nQ = mc * q_dim;
        const size_t nKV = mc * kv_dim;
        const size_t nF = mc * FFN;
        w.x = alloc_dev<float>(nH, dev);
        if (!skip_optional) w.norm = alloc_dev<float>(nH, dev);
        w.q = alloc_dev<float>(nQ, dev);
        w.k = alloc_dev<float>(nKV, dev);
        w.v = alloc_dev<float>(nKV, dev);
        w.gate = alloc_dev<float>(nQ, dev);
        w.qkvg = alloc_dev<float>(mc * (2 * q_dim + 2 * kv_dim), dev);
        w.attn = alloc_dev<float>(nQ, dev);
        if (!skip_optional) w.gated = alloc_dev<float>(nQ, dev);
        w.wo = alloc_dev<float>(nH, dev);
        if (!skip_optional) w.post = alloc_dev<float>(nH, dev);
        w.ffn_inp = alloc_dev<float>(nH, dev);
        if (!skip_optional) w.ffn_norm = alloc_dev<float>(nH, dev);
        w.ffn_gate = alloc_dev<float>(nF, dev);
        w.ffn_up = alloc_dev<float>(nF, dev);
        if (decode_mode) w.ffn_gu = alloc_dev<float>(2 * nF, dev);
        if (!skip_optional) w.glu = alloc_dev<float>(nF, dev);
        w.ffn_down = alloc_dev<float>(nH, dev);
        if (!skip_optional) w.post_ffn = alloc_dev<float>(nH, dev);
        w.whalf = alloc_bytes((size_t) 2 * FFN * H * 2, dev);
        w.xfold = alloc_bytes(nF * 2, dev);
        w.csfold = alloc_dev<float>(mc, dev);
        if (precise) w.wf32 = alloc_dev<float>((size_t) FFN * H, dev);
        w.xh = alloc_bytes(std::max(nF, mh * (size_t) H) * 2, dev);
        w.sinv = alloc_dev<float>(std::max(mc * (size_t) (FFN / 256), mh * (size_t) (H / 256)), dev);
        w.xs16 = alloc_dev<float>(std::max(mc * (size_t) (FFN / 16), mh * (size_t) (H / 16)), dev);
        if (dev == 0) w.ids = alloc_dev<int>(mc, dev);
        if (!cap_layers.empty()) {
            w.cap = alloc_dev<float>((size_t) mc * cap_layers.size() * H, dev);
        }
        if (dev == 0) {
            w.head_in = alloc_dev<float>(mh * H, dev);
            if (opt.need_all_logits) w.logits_all = alloc_dev<float>(mh * n_vocab, dev);
        }
        if (with_head) {
            w.head_in = alloc_dev<float>(mh * H, dev);
            w.last = alloc_dev<float>(H, dev);
            w.logits = alloc_dev<float>(n_vocab, dev);
            if (opt.need_all_logits) w.logits_all = alloc_dev<float>(mh * n_vocab, dev);
            w.targets = alloc_dev<int>(mc, dev);
            w.nll = alloc_dev<float>(mc, dev);
        }
    }

    const uint8_t * load_q4(const std::string & name, int dev) {
        const muse::Tensor & t = gguf.need(name);
        if (t.type != 12) throw std::runtime_error("engine: expected Q4_K tensor " + name);
        cudaSetDevice(dev);
        void * d = nullptr;
        ck(cudaMalloc(&d, t.nbytes), ("malloc " + name).c_str());
        {
            std::lock_guard<std::mutex> lk(alloc_mu);
            allocs.push_back({d, dev});
        }
        ck(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice), ("copy " + name).c_str());
        return (const uint8_t *) d;
    }

    const float * load_f32(const std::string & name, int dev) {
        const muse::Tensor & t = gguf.need(name);
        if (t.type != 0) throw std::runtime_error("engine: expected F32 tensor " + name);
        cudaSetDevice(dev);
        void * d = nullptr;
        ck(cudaMalloc(&d, t.nbytes), ("malloc " + name).c_str());
        {
            std::lock_guard<std::mutex> lk(alloc_mu);
            allocs.push_back({d, dev});
        }
        ck(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice), ("copy " + name).c_str());
        return (const float *) d;
    }

    void dump_tensor(const void * ptr, size_t bytes, const std::string & name) {
        if (!dump) return;
        std::vector<uint8_t> buf(bytes);
        ck(cudaMemcpy(buf.data(), ptr, bytes, cudaMemcpyDeviceToHost), "dump D2H");
        const std::string path = dump_dir + "/" + name;
        std::FILE * f = std::fopen(path.c_str(), "wb");
        if (f) {
            std::fwrite(buf.data(), 1, bytes, f);
            std::fclose(f);
        }
    }

    void run_layers(int begin, int end, int n, int start_pos) {
        const int dev = layers[begin].device;
        cudaSetDevice(dev);
        Workspace & w = ws[dev];
        const int64_t nH = (int64_t) n * H;
        const int64_t nQ = (int64_t) n * q_dim;
        const int64_t nKV = (int64_t) n * kv_dim;
        const int64_t nF = (int64_t) n * FFN;
        const float post_eps = 1e-8f;
        const float attn_scale = 1.0f / sqrtf((float) head_dim);
        // Use the fold prefill path for prompt chunks even in decode mode. The
        // target verify batches are at most n_draft+1 (16), so they keep the
        // decode-mode path; prompt chunks use fold and dequantize on demand.
        const bool use_fold = fold_mode || (decode_mode && n >= 64);
        const bool gemv_n1 = decode_mode && n == 1;
        const bool ffn_combined = decode_mode && !precise && !use_fold && !gemv_n1;
        const bool fused_norm = opt_fused_norm;
        const bool fused_gated = opt_fused_gated;
        const bool fused_swiglu = opt_fused_swiglu;
        const bool fused_post = opt_fused_post;
        const bool fused_chain = opt_fused_chain;
        const bool fused_attnfwht = opt_fused_attnfwht;
        auto gemm_fold = [&](const uint8_t * wt, int M, int K, float * Y) {
            muse::dequantize_q4k_half(wt, M, K, w.whalf);
            muse::gemm_fold_half(w.whalf, M, K, w.xfold, w.csfold, n, Y, false);
        };
        auto gemm_fold_split = [&](const uint8_t * wt, int M, int K, float * Y0, float * Y1,
                                   int Mhalf) {
            muse::dequantize_q4k_half(wt, M, K, w.whalf);
            muse::gemm_fold_half_split(w.whalf, M, K, w.xfold, w.csfold, n, Y0, Y1, Mhalf, false);
        };

        if (fused_chain) {
            const LayerDev & L0 = layers[begin];
            muse::rms_norm_prescale_fold(w.x, L0.attn_norm, n, H, eps, w.xfold, w.csfold, nullptr);
        }
        for (int il = begin; il < end; ++il) {
            const LayerDev & L = layers[il];
            if (L.device != dev) throw std::runtime_error("engine: layer split mismatch");
            if (capture_enabled && cap_slot[il] >= 0 && w.cap) {
                ck(cudaMemcpy(w.cap + (size_t) cap_slot[il] * opt.max_chunk * H, w.x,
                              (size_t) n * H * sizeof(float), cudaMemcpyDeviceToDevice),
                   "capture residual");
            }

            const bool d0 = dump && il == 0;
            // pre-attention norm, shared by q/k/v/gate projections
            if (fused_chain) {
                // prepared by the stage prologue or the previous layer's fused chain
            } else if (fused_norm) {
                muse::rms_norm_prescale_fold(w.x, L.attn_norm, n, H, eps, w.xfold, w.csfold,
                                             d0 ? w.norm : nullptr);
                if (d0) dump_tensor(w.norm, (size_t) nH * sizeof(float), "muse_attn_norm_0.bin");
            } else {
                muse::rms_norm_f32(w.x, L.attn_norm, n, H, eps, w.norm);
                if (d0) dump_tensor(w.norm, (size_t) nH * sizeof(float), "muse_attn_norm_0.bin");
            }
            if (precise) {
                muse::gemm_q4k_sgemm(L.wq, q_dim, H, w.norm, n, w.q, w.wf32);
                muse::gemm_q4k_sgemm(L.wk, kv_dim, H, w.norm, n, w.k, w.wf32);
                muse::gemm_q4k_sgemm(L.wv, kv_dim, H, w.norm, n, w.v, w.wf32);
                muse::gemm_q4k_sgemm(L.wgate, q_dim, H, w.norm, n, w.gate, w.wf32);
            } else if (use_fold) {
                if (!fused_norm) muse::prescale_activations_fold(w.norm, n, H, w.xfold, w.csfold);
                if (L.hc_qkvg) {
                    muse::gemm_fold_half(L.hc_qkvg, 2 * q_dim + 2 * kv_dim, H, w.xfold, w.csfold,
                                         n, w.qkvg, false);
                } else {
                    gemm_fold(L.wq, 2 * q_dim + 2 * kv_dim, H, w.qkvg);
                }
                muse::split_qkvg_f32(w.qkvg, n, q_dim, kv_dim, w.q, w.k, w.v, w.gate);
            } else if (gemv_n1) {
                muse::gemv_q4k(L.wq, 2 * q_dim + 2 * kv_dim, H, w.norm, w.qkvg);
                muse::split_qkvg_f32(w.qkvg, 1, q_dim, kv_dim, w.q, w.k, w.v, w.gate);
            } else {
                muse::prepare_activations(w.norm, n, H, w.xh, w.sinv, w.xs16);
                muse::gemm_q4k_h2_prepared(L.wq, 2 * q_dim + 2 * kv_dim, H, w.xh, w.sinv, w.xs16,
                                           n, w.qkvg, false);
                muse::split_qkvg_f32(w.qkvg, n, q_dim, kv_dim, w.q, w.k, w.v, w.gate);
            }
            if (d0) {
                dump_tensor(w.q, (size_t) nQ * sizeof(float), "muse_q_raw_0.bin");
                dump_tensor(w.k, (size_t) nKV * sizeof(float), "muse_k_raw_0.bin");
                dump_tensor(w.v, (size_t) nKV * sizeof(float), "muse_v_raw_0.bin");
                dump_tensor(w.gate, (size_t) nQ * sizeof(float), "muse_attn_gate_proj_0.bin");
            }

            muse::rms_norm_heads_f32(w.q, L.q_norm, n, n_head, head_dim, eps, w.q);
            muse::rms_norm_heads_f32(w.k, L.k_norm, n, n_kv, head_dim, eps, w.k);
            if (d0) {
                dump_tensor(w.q, (size_t) nQ * sizeof(float), "muse_q_normed_0.bin");
                dump_tensor(w.k, (size_t) nKV * sizeof(float), "muse_k_normed_0.bin");
            }
            // Muse applies RoPE only on SWA layers (hparams.rope_pattern = is_swa_impl).
            if (L.is_swa) {
                muse::rope_norm_f32(w.q, n, n_head, head_dim, head_dim, start_pos, freq_base);
                muse::rope_norm_f32(w.k, n, n_kv, head_dim, head_dim, start_pos, freq_base);
            }
            if (d0) {
                dump_tensor(w.q, (size_t) nQ * sizeof(float), "muse_q_rope_0.bin");
                dump_tensor(w.k, (size_t) nKV * sizeof(float), "muse_k_rope_0.bin");
            }

            // Mandatory KV Hadamard rotations: H128 on Q/K, H64 on V; K/V rotation is
            // fused into the q8_0 cache store.
            muse::fwht_rotate_f32(w.q, n, n_head, head_dim, 128);
            muse::kv_cache_store_rot(L.kv, w.k, w.v, n, start_pos);
            muse::attention_prefill(w.q, L.kv, w.attn, n, n_head, start_pos, window, attn_scale);
            if (fused_attnfwht) {
                muse::fwht64_sigmoid_gate_prescale_fold(w.attn, w.gate, n, q_dim,
                                                        w.xfold, w.csfold, d0 ? w.gated : nullptr);
                if (d0) dump_tensor(w.gated, (size_t) nQ * sizeof(float), "muse_attn_gated_0.bin");
            } else {
                muse::fwht_rotate_f32(w.attn, n, n_head, head_dim, 64);
                if (d0) dump_tensor(w.attn, (size_t) nQ * sizeof(float), "muse_attn_out_0.bin");
                if (fused_gated) {
                    muse::sigmoid_gate_prescale_fold(w.attn, w.gate, n, q_dim, w.xfold, w.csfold,
                                                     d0 ? w.gated : nullptr);
                    if (d0) dump_tensor(w.gated, (size_t) nQ * sizeof(float), "muse_attn_gated_0.bin");
                } else {
                    muse::sigmoid_gate_f32(w.attn, w.gate, nQ, w.gated);
                    if (d0) dump_tensor(w.gated, (size_t) nQ * sizeof(float), "muse_attn_gated_0.bin");
                }
            }

            if (precise) {
                muse::gemm_q4k_sgemm(L.wo, H, q_dim, w.gated, n, w.wo, w.wf32);
            } else if (use_fold) {
                if (!fused_gated) muse::prescale_activations_fold(w.gated, n, q_dim, w.xfold, w.csfold);
                if (L.hc_wo) {
                    muse::gemm_fold_half(L.hc_wo, H, q_dim, w.xfold, w.csfold, n, w.wo, false);
                } else {
                    gemm_fold(L.wo, H, q_dim, w.wo);
                }
            } else if (gemv_n1) {
                muse::gemv_q4k(L.wo, H, q_dim, w.gated, w.wo);
            } else {
                muse::prepare_activations(w.gated, n, q_dim, w.xh, w.sinv, w.xs16);
                muse::gemm_q4k_h2_prepared(L.wo, H, q_dim, w.xh, w.sinv, w.xs16, n, w.wo, false);
            }
            if (d0) dump_tensor(w.wo, (size_t) nH * sizeof(float), "muse_attn_o_proj_0.bin");
            if (fused_chain) {
                muse::rms_norm_add_prescale_fold(w.wo, w.x, L.attn_post_norm, L.ffn_norm,
                                                  n, H, post_eps, eps, w.ffn_inp, nullptr,
                                                  w.xfold, w.csfold, nullptr);
            } else if (fused_post) {
                muse::rms_norm_add_fold(w.wo, w.x, L.attn_post_norm, n, H, post_eps, w.ffn_inp,
                                        d0 ? w.post : nullptr);
                if (d0) dump_tensor(w.post, (size_t) nH * sizeof(float), "muse_attn_post_norm_0.bin");
                if (d0) dump_tensor(w.ffn_inp, (size_t) nH * sizeof(float), "muse_ffn_inp_0.bin");
            } else {
                muse::rms_norm_f32(w.wo, L.attn_post_norm, n, H, post_eps, w.post);
                if (d0) dump_tensor(w.post, (size_t) nH * sizeof(float), "muse_attn_post_norm_0.bin");
                muse::add_f32(w.post, w.x, nH, w.ffn_inp);
                if (d0) dump_tensor(w.ffn_inp, (size_t) nH * sizeof(float), "muse_ffn_inp_0.bin");
            }

            // FFN
            if (fused_chain) {
                // xfold/csfold prepared by the fused post-attention norm+add
            } else if (fused_norm) {
                muse::rms_norm_prescale_fold(w.ffn_inp, L.ffn_norm, n, H, eps, w.xfold, w.csfold,
                                             d0 ? w.ffn_norm : nullptr);
                if (d0) dump_tensor(w.ffn_norm, (size_t) nH * sizeof(float), "muse_ffn_norm_0.bin");
            } else {
                muse::rms_norm_f32(w.ffn_inp, L.ffn_norm, n, H, eps, w.ffn_norm);
                if (d0) dump_tensor(w.ffn_norm, (size_t) nH * sizeof(float), "muse_ffn_norm_0.bin");
            }
            if (precise) {
                muse::gemm_q4k_sgemm(L.wffn_gate, FFN, H, w.ffn_norm, n, w.ffn_gate, w.wf32);
                muse::gemm_q4k_sgemm(L.wffn_up, FFN, H, w.ffn_norm, n, w.ffn_up, w.wf32);
            } else if (use_fold) {
                if (!fused_norm) muse::prescale_activations_fold(w.ffn_norm, n, H, w.xfold, w.csfold);
                const int bn_sep = muse::fold_choose_bn(FFN, n);
                const int bn_comb = muse::fold_choose_bn(2 * FFN, n);
                const int mt_sep = (FFN + 127) / 128;
                const int mt_comb = (2 * FFN + 127) / 128;
                const int nt_sep = (n + bn_sep - 1) / bn_sep;
                const int nt_comb = (n + bn_comb - 1) / bn_comb;
                const int waves_sep = 2 * ((mt_sep * nt_sep + 55) / 56);
                const int waves_comb = (mt_comb * nt_comb + 55) / 56;
                if (bn_sep == bn_comb && waves_comb < waves_sep) {
                    if (L.hc_ffn) {
                        muse::gemm_fold_half_split(L.hc_ffn, 2 * FFN, H, w.xfold, w.csfold,
                                                   n, w.ffn_gate, w.ffn_up, FFN, false);
                    } else {
                        gemm_fold_split(L.wffn_gate, 2 * FFN, H, w.ffn_gate, w.ffn_up, FFN);
                    }
                } else if (L.hc_ffn) {
                    muse::gemm_fold_half(L.hc_ffn, FFN, H, w.xfold, w.csfold, n, w.ffn_gate, false);
                    muse::gemm_fold_half((const uint8_t *) L.hc_ffn + (size_t) FFN * H * 2,
                                         FFN, H, w.xfold, w.csfold, n, w.ffn_up, false);
                } else {
                    gemm_fold(L.wffn_gate, FFN, H, w.ffn_gate);
                    gemm_fold(L.wffn_up, FFN, H, w.ffn_up);
                }
            } else if (gemv_n1) {
                muse::gemv_q4k(L.wffn_gate, FFN, H, w.ffn_norm, w.ffn_gate);
                muse::gemv_q4k(L.wffn_up, FFN, H, w.ffn_norm, w.ffn_up);
            } else if (ffn_combined) {
                muse::prepare_activations(w.ffn_norm, n, H, w.xh, w.sinv, w.xs16);
                muse::gemm_q4k_h2_prepared(L.wffn_gate, 2 * FFN, H, w.xh, w.sinv, w.xs16,
                                           n, w.ffn_gu, false);
            } else {
                muse::prepare_activations(w.ffn_norm, n, H, w.xh, w.sinv, w.xs16);
                muse::gemm_q4k_h2_prepared(L.wffn_gate, FFN, H, w.xh, w.sinv, w.xs16, n, w.ffn_gate, false);
                muse::gemm_q4k_h2_prepared(L.wffn_up, FFN, H, w.xh, w.sinv, w.xs16, n, w.ffn_up, false);
            }
            if (d0 && !ffn_combined) {
                dump_tensor(w.ffn_gate, (size_t) nF * sizeof(float), "muse_ffn_gate_0.bin");
                dump_tensor(w.ffn_up, (size_t) nF * sizeof(float), "muse_ffn_up_0.bin");
            }
            if (fused_swiglu) {
                muse::swiglu_prescale_fold(w.ffn_gate, w.ffn_up, n, FFN, w.xfold, w.csfold,
                                           d0 ? w.glu : nullptr);
                if (d0) dump_tensor(w.glu, (size_t) nF * sizeof(float), "muse_ffn_swiglu_0.bin");
            } else if (ffn_combined) {
                muse::swiglu_split_f32(w.ffn_gu, n, FFN, w.glu);
                if (d0) dump_tensor(w.glu, (size_t) nF * sizeof(float), "muse_ffn_swiglu_0.bin");
            } else {
                muse::swiglu_f32(w.ffn_gate, w.ffn_up, nF, w.glu);
                if (d0) dump_tensor(w.glu, (size_t) nF * sizeof(float), "muse_ffn_swiglu_0.bin");
            }
            if (precise) {
                muse::gemm_q4k_sgemm(L.wffn_down, H, FFN, w.glu, n, w.ffn_down, w.wf32);
            } else if (use_fold) {
                if (!fused_swiglu) muse::prescale_activations_fold(w.glu, n, FFN, w.xfold, w.csfold);
                if (L.hc_down) {
                    muse::gemm_fold_half(L.hc_down, H, FFN, w.xfold, w.csfold, n, w.ffn_down, false);
                } else {
                    gemm_fold(L.wffn_down, H, FFN, w.ffn_down);
                }
            } else if (gemv_n1) {
                muse::gemv_q4k(L.wffn_down, H, FFN, w.glu, w.ffn_down);
            } else {
                muse::prepare_activations(w.glu, n, FFN, w.xh, w.sinv, w.xs16);
                muse::gemm_q4k_h2_prepared(L.wffn_down, H, FFN, w.xh, w.sinv, w.xs16, n, w.ffn_down, false);
            }
            if (d0) dump_tensor(w.ffn_down, (size_t) nH * sizeof(float), "muse_ffn_out_0.bin");
            if (fused_chain) {
                if (il + 1 < end) {
                    muse::rms_norm_add_prescale_fold(w.ffn_down, w.ffn_inp, L.ffn_post_norm,
                                                     layers[il + 1].attn_norm, n, H, post_eps, eps,
                                                     w.x, nullptr, w.xfold, w.csfold, nullptr);
                } else {
                    muse::rms_norm_add_fold(w.ffn_down, w.ffn_inp, L.ffn_post_norm, n, H, post_eps,
                                            w.x, nullptr);
                }
            } else if (fused_post) {
                muse::rms_norm_add_fold(w.ffn_down, w.ffn_inp, L.ffn_post_norm, n, H, post_eps, w.x,
                                        d0 ? w.post_ffn : nullptr);
                if (d0) dump_tensor(w.post_ffn, (size_t) nH * sizeof(float), "muse_ffn_post_norm_0.bin");
            } else {
                muse::rms_norm_f32(w.ffn_down, L.ffn_post_norm, n, H, post_eps, w.post_ffn);
                if (d0) dump_tensor(w.post_ffn, (size_t) nH * sizeof(float), "muse_ffn_post_norm_0.bin");
                muse::add_f32(w.post_ffn, w.ffn_inp, nH, w.x);
            }
            dump_tensor(w.x, (size_t) nH * sizeof(float), "muse_l_out_" + std::to_string(il) + ".bin");
        }
    }

    void copy_capture_to_host(int dev, int offset, int n) {
        if (cap_layers.empty() || n <= 0) return;
        cudaSetDevice(dev);
        Workspace & w = ws[dev];
        for (int s = 0; s < (int) cap_layers.size(); ++s) {
            const int il = cap_layers[s];
            if (layers[il].device != dev) continue;
            const float * src = w.cap + (size_t) s * opt.max_chunk * H;
            float * dst = cap_host.data() + ((size_t) offset * cap_layers.size() + s) * H;
            ck(cudaMemcpy2D(dst, (size_t) cap_layers.size() * H * sizeof(float), src,
                            (size_t) H * sizeof(float), (size_t) H * sizeof(float), (size_t) n,
                            cudaMemcpyDeviceToHost), "capture D2H");
        }
    }

    void embed_chunk(Workspace & w, const int * ids, int n) {
        if (n <= 0) return;
        cudaSetDevice(0);
        for (int i = 0; i < n; ++i) {
            const int id = ids[i];
            std::memcpy(emb_gather.data() + (size_t) i * emb_row_bytes,
                        emb_host + (size_t) id * emb_row_bytes, (size_t) emb_row_bytes);
            emb_rids[(size_t) i] = i;
        }
        ck(cudaMemcpy(emb_rows_dev, emb_gather.data(), (size_t) n * emb_row_bytes,
                      cudaMemcpyHostToDevice), "copy emb rows");
        ck(cudaMemcpy(w.ids, emb_rids.data(), (size_t) n * sizeof(int),
                      cudaMemcpyHostToDevice), "copy emb row ids");
        muse::embedding_q4k_rows(emb_rows_dev, H, n, w.ids, w.x);
    }

    void embedding_rows_into(const int * ids, int n, float * out_dev) {
        if (n <= 0) return;
        cudaSetDevice(0);
        for (int off = 0; off < n; off += opt.max_chunk) {
            const int rows = std::min(opt.max_chunk, n - off);
            for (int i = 0; i < rows; ++i) {
                const int id = ids[off + i];
                std::memcpy(emb_gather.data() + (size_t) i * emb_row_bytes,
                            emb_host + (size_t) id * emb_row_bytes, (size_t) emb_row_bytes);
                emb_rids[(size_t) i] = i;
            }
            ck(cudaMemcpy(emb_rows_dev, emb_gather.data(), (size_t) rows * emb_row_bytes,
                          cudaMemcpyHostToDevice), "copy emb rows");
            ck(cudaMemcpy(ws[0].ids, emb_rids.data(), (size_t) rows * sizeof(int),
                          cudaMemcpyHostToDevice), "copy emb row ids");
            muse::embedding_q4k_rows(emb_rows_dev, H, rows, ws[0].ids, out_dev + (size_t) off * H);
        }
    }

    void head_logits_from_host(const float * hidden_host, int rows, float * logits_host, bool apply_target_transform) {
        if (rows <= 0) return;
        ensure_head();
        cudaSetDevice(1);
        Workspace & w = ws[1];
        if (!w.head_in || !w.logits_all) throw std::runtime_error("head_logits_from_host: decode workspace");
        const bool prof = std::getenv("MUSE_HEAD_PROFILE") != nullptr;
        auto tp0 = std::chrono::steady_clock::now();
        ck(cudaMemcpy(w.head_in, hidden_host, (size_t) rows * H * sizeof(float),
                      cudaMemcpyHostToDevice), "copy head input");
        if (prof) ck(cudaDeviceSynchronize(), "head prof h2d");
        auto tp1 = std::chrono::steady_clock::now();
        muse::prepare_activations(w.head_in, rows, H, w.xh, w.sinv, w.xs16);
        if (prof) ck(cudaDeviceSynchronize(), "head prof prep");
        auto tp2 = std::chrono::steady_clock::now();
        muse::gemm_q4k_h2_prepared(d_out, n_vocab, H, w.xh, w.sinv, w.xs16, rows, w.logits_all, false);
        if (prof) ck(cudaDeviceSynchronize(), "head prof gemm");
        auto tp3 = std::chrono::steady_clock::now();
        if (apply_target_transform) {
            muse::logits_scale_softcap_f32(w.logits_all, (int64_t) rows * n_vocab, logit_scale, softcap);
        }
        ck(cudaMemcpy(logits_host, w.logits_all, (size_t) rows * n_vocab * sizeof(float),
                      cudaMemcpyDeviceToHost), "copy head logits");
        ck(cudaDeviceSynchronize(), "head logits sync");
        if (prof) {
            auto tp4 = std::chrono::steady_clock::now();
            auto dms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            std::cerr << "head_profile rows=" << rows << " h2d=" << dms(tp0, tp1)
                      << " prep=" << dms(tp1, tp2) << " gemm=" << dms(tp2, tp3)
                      << " d2h=" << dms(tp3, tp4) << "\n";
        }
    }

    void ensure_topk_buffers(int dev) {
        if (topk_ids_dev[dev]) return;
        topk_ids_dev[dev] = alloc_dev<int>(4096, dev);
        topk_vals_dev[dev] = alloc_dev<float>(4096, dev);
    }

    void head_shard_topk(int dev, const uint8_t * W, int M, const float * hidden_host,
                         int rows, int k, int * ids_host, float * vals_host) {
        cudaSetDevice(dev);
        Workspace & w = ws[dev];
        if (!w.head_in || !w.logits_all) throw std::runtime_error("head shard: decode workspace");
        ck(cudaMemcpy(w.head_in, hidden_host, (size_t) rows * H * sizeof(float),
                      cudaMemcpyHostToDevice), "copy shard input");
        muse::prepare_activations(w.head_in, rows, H, w.xh, w.sinv, w.xs16);
        muse::gemm_q4k_h2_prepared(W, M, H, w.xh, w.sinv, w.xs16, rows, w.logits_all, false);
        muse::topk_rows_f32(w.logits_all, rows, M, k, topk_ids_dev[dev], topk_vals_dev[dev]);
        ck(cudaMemcpy(ids_host, topk_ids_dev[dev], (size_t) rows * k * sizeof(int),
                      cudaMemcpyDeviceToHost), "copy shard topk ids");
        ck(cudaMemcpy(vals_host, topk_vals_dev[dev], (size_t) rows * k * sizeof(float),
                      cudaMemcpyDeviceToHost), "copy shard topk vals");
        ck(cudaDeviceSynchronize(), "shard topk sync");
    }

    void head_topk_from_host(const float * hidden_host, int rows, int k, int * ids_host, float * vals_host) {
        if (rows <= 0 || k <= 0) return;
        if ((size_t) rows * k > 4096) throw std::runtime_error("head_topk_from_host: too many outputs");
        ensure_head_split();
        ensure_topk_buffers(0);
        ensure_topk_buffers(1);
        const size_t row_bytes = (size_t) (H / 256) * 144;
        std::vector<int> ids0((size_t) rows * k), ids1((size_t) rows * k);
        std::vector<float> vals0((size_t) rows * k), vals1((size_t) rows * k);
        std::exception_ptr ep0, ep1;
        std::thread t0([&]() {
            try {
                head_shard_topk(0, d_out0, head_m0, hidden_host, rows, k, ids0.data(), vals0.data());
            } catch (...) { ep0 = std::current_exception(); }
        });
        std::thread t1([&]() {
            try {
                head_shard_topk(1, d_out + (size_t) head_m0 * row_bytes, head_m1,
                                hidden_host, rows, k, ids1.data(), vals1.data());
            } catch (...) { ep1 = std::current_exception(); }
        });
        t0.join();
        t1.join();
        if (ep0) std::rethrow_exception(ep0);
        if (ep1) std::rethrow_exception(ep1);
        for (int r = 0; r < rows; ++r) {
            int i0 = 0, i1 = 0;
            for (int t = 0; t < k; ++t) {
                bool take0;
                if (i0 < k && i1 < k) {
                    const float a = vals0[(size_t) r * k + i0];
                    const float b = vals1[(size_t) r * k + i1];
                    const int ia = ids0[(size_t) r * k + i0];
                    const int ib = ids1[(size_t) r * k + i1] + head_m0;
                    take0 = a > b || (a == b && ia < ib);
                } else {
                    take0 = i0 < k;
                }
                if (take0) {
                    ids_host[(size_t) r * k + t] = ids0[(size_t) r * k + i0];
                    vals_host[(size_t) r * k + t] = vals0[(size_t) r * k + i0];
                    ++i0;
                } else {
                    ids_host[(size_t) r * k + t] = ids1[(size_t) r * k + i1] + head_m0;
                    vals_host[(size_t) r * k + t] = vals1[(size_t) r * k + i1];
                    ++i1;
                }
            }
        }
    }

    void verify_argmax_last_chunk(int rows, int * ids_host) {
        if (rows <= 0) return;
        if (last_chunk_n <= 0 || rows > last_chunk_n) throw std::runtime_error("verify_argmax: bad rows");
        ensure_head();
        ensure_topk_buffers(1);
        cudaSetDevice(1);
        Workspace & w = ws[1];
        if (!w.logits_all) throw std::runtime_error("verify_argmax: decode workspace");
        muse::rms_norm_f32(w.x, d_out_norm, last_chunk_n, H, eps, w.ffn_inp);
        muse::prepare_activations(w.ffn_inp, rows, H, w.xh, w.sinv, w.xs16);
        muse::gemm_q4k_h2_prepared(d_out, n_vocab, H, w.xh, w.sinv, w.xs16, rows, w.logits_all, false);
        muse::logits_scale_softcap_f32(w.logits_all, (int64_t) rows * n_vocab, logit_scale, softcap);
        muse::argmax_rows_f32(w.logits_all, rows, n_vocab, topk_ids_dev[1]);
        ck(cudaMemcpy(ids_host, topk_ids_dev[1], (size_t) rows * sizeof(int),
                      cudaMemcpyDeviceToHost), "copy verify argmax");
        ck(cudaDeviceSynchronize(), "verify argmax sync");
    }

    void restore_ffn(LayerDev & L, int il, int dev) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const muse::Tensor & tfg = gguf.need(p + "ffn_gate.weight");
        const muse::Tensor & tfu = gguf.need(p + "ffn_up.weight");
        cudaSetDevice(dev);
        void * d = nullptr;
        ck(cudaMalloc(&d, tfg.nbytes + tfu.nbytes), "restore ffn gate/up");
        {
            std::lock_guard<std::mutex> lk(alloc_mu);
            allocs.push_back({d, dev});
        }
        uint8_t * q = (uint8_t *) d;
        ck(cudaMemcpy(q, tfg.data, tfg.nbytes, cudaMemcpyHostToDevice), "restore ffn_gate");
        L.wffn_gate = q;
        q += tfg.nbytes;
        ck(cudaMemcpy(q, tfu.data, tfu.nbytes, cudaMemcpyHostToDevice), "restore ffn_up");
        L.wffn_up = q;
    }
    void restore_down(LayerDev & L, int il, int dev) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const muse::Tensor & t = gguf.need(p + "ffn_down.weight");
        cudaSetDevice(dev);
        void * d = nullptr;
        ck(cudaMalloc(&d, t.nbytes), "restore ffn_down");
        {
            std::lock_guard<std::mutex> lk(alloc_mu);
            allocs.push_back({d, dev});
        }
        ck(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice), "restore ffn_down");
        L.wffn_down = (const uint8_t *) d;
    }
    void restore_qkvg(LayerDev & L, int il, int dev) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const muse::Tensor & tq = gguf.need(p + "attn_q.weight");
        const muse::Tensor & tk = gguf.need(p + "attn_k.weight");
        const muse::Tensor & tv = gguf.need(p + "attn_v.weight");
        const muse::Tensor & tg = gguf.need(p + "attn_gate.weight");
        const size_t total = tq.nbytes + tk.nbytes + tv.nbytes + tg.nbytes;
        cudaSetDevice(dev);
        void * d = nullptr;
        ck(cudaMalloc(&d, total), "restore qkvg");
        {
            std::lock_guard<std::mutex> lk(alloc_mu);
            allocs.push_back({d, dev});
        }
        uint8_t * q = (uint8_t *) d;
        ck(cudaMemcpy(q, tq.data, tq.nbytes, cudaMemcpyHostToDevice), "restore attn_q");
        L.wq = q; q += tq.nbytes;
        ck(cudaMemcpy(q, tk.data, tk.nbytes, cudaMemcpyHostToDevice), "restore attn_k");
        L.wk = q; q += tk.nbytes;
        ck(cudaMemcpy(q, tv.data, tv.nbytes, cudaMemcpyHostToDevice), "restore attn_v");
        L.wv = q; q += tv.nbytes;
        ck(cudaMemcpy(q, tg.data, tg.nbytes, cudaMemcpyHostToDevice), "restore attn_gate");
        L.wgate = q;
    }
    void restore_wo(LayerDev & L, int il, int dev) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const muse::Tensor & t = gguf.need(p + "attn_output.weight");
        cudaSetDevice(dev);
        void * d = nullptr;
        ck(cudaMalloc(&d, t.nbytes), "restore wo");
        {
            std::lock_guard<std::mutex> lk(alloc_mu);
            allocs.push_back({d, dev});
        }
        ck(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice), "restore wo");
        L.wo = (const uint8_t *) d;
    }

    bool evict_one(int dev) {
        for (int pass = 0; pass < 4; ++pass) {
            for (int il = 0; il < n_layers; ++il) {
                LayerDev & L = layers[il];
                if (L.device != dev) continue;
                if (pass == 0 && L.hc_ffn) {
                    free_owned(L.hc_ffn); L.hc_ffn = nullptr;
                    restore_ffn(L, il, dev); return true;
                }
                if (pass == 1 && L.hc_down) {
                    free_owned(L.hc_down); L.hc_down = nullptr;
                    restore_down(L, il, dev); return true;
                }
                if (pass == 2 && L.hc_qkvg) {
                    free_owned(L.hc_qkvg); L.hc_qkvg = nullptr;
                    restore_qkvg(L, il, dev); return true;
                }
                if (pass == 3 && L.hc_wo) {
                    free_owned(L.hc_wo); L.hc_wo = nullptr;
                    restore_wo(L, il, dev); return true;
                }
            }
        }
        return false;
    }

    void ensure_head() {
        if (head_loaded) return;
        const muse::Tensor & t = gguf.need("output.weight");
        const size_t need = t.nbytes + 64ull * 1024 * 1024;
        for (;;) {
            cudaSetDevice(1);
            size_t fb = 0, total = 0;
            ck(cudaMemGetInfo(&fb, &total), "head meminfo");
            if (fb >= need) break;
            if (!evict_one(1)) throw std::runtime_error("engine: cannot free VRAM for output head");
        }
        d_out = load_q4("output.weight", 1);
        head_loaded = true;
    }

    void ensure_head_split() {
        ensure_head();
        if (d_out0) return;
        const muse::Tensor & t = gguf.need("output.weight");
        const size_t row_bytes = (size_t) (H / 256) * 144;
        head_m0 = n_vocab / 2;
        head_m1 = n_vocab - head_m0;
        if ((size_t) n_vocab * row_bytes != t.nbytes) {
            throw std::runtime_error("engine: output head row size mismatch");
        }
        const size_t bytes0 = (size_t) head_m0 * row_bytes;
        cudaSetDevice(0);
        size_t fb = 0, total = 0;
        ck(cudaMemGetInfo(&fb, &total), "head shard meminfo");
        if (fb < bytes0 + 64ull * 1024 * 1024) {
            throw std::runtime_error("engine: cannot fit output head shard on GPU0");
        }
        void * d = nullptr;
        ck(cudaMalloc(&d, bytes0), "malloc output head shard0");
        {
            std::lock_guard<std::mutex> lk(alloc_mu);
            allocs.push_back({d, 0});
        }
        ck(cudaMemcpy(d, t.data, bytes0, cudaMemcpyHostToDevice), "copy output head shard0");
        d_out0 = (const uint8_t *) d;
    }

    void nll_last_chunk(const int * targets_host, int n_rows, float * nll_host) {
        ensure_head();
        if (n_rows <= 0) return;
        if (last_chunk_n <= 0 || n_rows > last_chunk_n) throw std::runtime_error("engine: bad nll rows");
        cudaSetDevice(1);
        Workspace & w = ws[1];
        if (!w.logits_all) throw std::runtime_error("engine: logits_all not allocated (need_all_logits)");
        float * hnorm = w.ffn_inp;
        void * hxh = (void *) w.ffn_gate;
        muse::rms_norm_f32(w.x, d_out_norm, last_chunk_n, H, eps, hnorm);
        if (precise) {
            muse::gemm_q4k_sgemm_tiled(d_out, n_vocab, H, hnorm, last_chunk_n, w.logits_all,
                                       w.wf32, 8192, n_vocab);
        } else {
            muse::prepare_activations(hnorm, last_chunk_n, H, hxh, w.sinv, w.xs16);
            muse::gemm_q4k_h2_prepared(d_out, n_vocab, H, hxh, w.sinv, w.xs16, last_chunk_n,
                                       w.logits_all, false);
        }
        muse::logits_scale_softcap_f32(w.logits_all, (int64_t) last_chunk_n * n_vocab, logit_scale, softcap);
        ck(cudaMemcpy(w.targets, targets_host, (size_t) n_rows * sizeof(int), cudaMemcpyHostToDevice),
           "copy nll targets");
        muse::nll_targets_f32(w.logits_all, w.targets, n_rows, n_vocab, w.nll);
        ck(cudaMemcpy(nll_host, w.nll, (size_t) n_rows * sizeof(float), cudaMemcpyDeviceToHost), "copy nll");
        ck(cudaDeviceSynchronize(), "nll sync");
    }

    void logits_last_chunk(int n_rows, float * logits_host) {
        ensure_head();
        if (n_rows <= 0) return;
        if (last_chunk_n <= 0 || n_rows > last_chunk_n) throw std::runtime_error("engine: bad logits rows");
        cudaSetDevice(1);
        Workspace & w = ws[1];
        if (!w.logits_all) throw std::runtime_error("engine: logits_all not allocated (need_all_logits)");
        float * hnorm = w.ffn_inp;
        void * hxh = (void *) w.ffn_gate;
        muse::rms_norm_f32(w.x, d_out_norm, last_chunk_n, H, eps, hnorm);
        if (precise) {
            muse::gemm_q4k_sgemm_tiled(d_out, n_vocab, H, hnorm, last_chunk_n, w.logits_all,
                                       w.wf32, 8192, n_vocab);
        } else {
            muse::prepare_activations(hnorm, last_chunk_n, H, hxh, w.sinv, w.xs16);
            muse::gemm_q4k_h2_prepared(d_out, n_vocab, H, hxh, w.sinv, w.xs16, last_chunk_n,
                                       w.logits_all, false);
        }
        muse::logits_scale_softcap_f32(w.logits_all, (int64_t) last_chunk_n * n_vocab, logit_scale, softcap);
        ck(cudaMemcpy(logits_host, w.logits_all, (size_t) n_rows * n_vocab * sizeof(float),
                      cudaMemcpyDeviceToHost), "copy all logits");
        ck(cudaDeviceSynchronize(), "all logits sync");
    }

    void final_logits(int last_n, float * logits_host) {
        ensure_head();
        cudaSetDevice(1);
        Workspace & w = ws[1];
        float * hnorm = w.ffn_inp;
        void * hxh = (void *) w.ffn_gate;
        muse::rms_norm_f32(w.x, d_out_norm, last_n, H, eps, hnorm);
        dump_tensor(hnorm, (size_t) last_n * H * sizeof(float), "muse_result_norm.bin");
        if (precise) {
            const float * xrow = hnorm + (size_t) (last_n - 1) * H;
            muse::gemm_q4k_sgemm_tiled(d_out, n_vocab, H, xrow, 1, w.logits, w.wf32, 8192, n_vocab);
        } else if (decode_mode) {
            const float * xrow = hnorm + (size_t) (last_n - 1) * H;
            muse::gemv_q4k(d_out, n_vocab, H, xrow, w.logits);
        } else {
            ck(cudaMemcpy(w.last, hnorm + (size_t) (last_n - 1) * H, (size_t) H * sizeof(float),
                          cudaMemcpyDeviceToDevice), "copy last hidden");
            muse::prepare_activations(w.last, 1, H, w.xh, w.sinv, w.xs16);
            muse::gemm_q4k_h2_prepared(d_out, n_vocab, H, w.xh, w.sinv, w.xs16, 1, w.logits, false);
        }
        muse::logits_scale_softcap_f32(w.logits, n_vocab, logit_scale, softcap);
        ck(cudaMemcpy(logits_host, w.logits, (size_t) n_vocab * sizeof(float), cudaMemcpyDeviceToHost), "copy logits");
        ck(cudaDeviceSynchronize(), "final sync");
    }

    void prefill(const int * ids, int N, int start_pos, bool compute_logits, float * logits_host) {
        if (N <= 0) return;
        if (start_pos < 0 || start_pos + N > opt.max_ctx) throw std::runtime_error("engine: context overflow");
        const bool cap = capture_enabled && !cap_layers.empty();
        cap_tokens = cap ? N : 0;
        if (cap) cap_host.assign((size_t) N * cap_layers.size() * H, 0.f);
        else cap_host.clear();
        if (opt.capture_output_hidden) {
            hidden_host.assign((size_t) N * H, 0.f);
            hidden_rows = N;
        } else {
            hidden_rows = 0;
        }
        const int nchunks = (N + opt.max_chunk - 1) / opt.max_chunk;
        const int last_n = N - (nchunks - 1) * opt.max_chunk;
        last_chunk_n = last_n;

        if (const char * np = std::getenv("MUSE_NO_PIPELINE"); np && std::atoi(np) != 0) {
            int offset = 0;
            while (offset < N) {
                const int n = std::min(opt.max_chunk, N - offset);
                cudaSetDevice(0);
                ck(cudaMemcpy(ws[0].ids, ids + offset, (size_t) n * sizeof(int), cudaMemcpyHostToDevice), "copy ids");
                embed_chunk(ws[0], ids + offset, n);
                muse::rms_norm_f32(ws[0].x, nullptr, n, H, eps, ws[0].x);
                run_layers(0, split, n, start_pos + offset);
                ck(cudaDeviceSynchronize(), "stage0 sync");
                if (capture_enabled) copy_capture_to_host(0, offset, n);
                ck(cudaMemcpy(h_stage[0], ws[0].x, (size_t) n * H * sizeof(float),
                              cudaMemcpyDeviceToHost), "stage0 D2H");
                cudaSetDevice(1);
                ck(cudaMemcpy(ws[1].x, h_stage[0], (size_t) n * H * sizeof(float),
                              cudaMemcpyHostToDevice), "stage1 H2D");
                run_layers(split, n_layers, n, start_pos + offset);
                ck(cudaDeviceSynchronize(), "stage1 sync");
                if (capture_enabled) copy_capture_to_host(1, offset, n);
                if (opt.capture_output_hidden) {
                    muse::rms_norm_f32(ws[1].x, d_out_norm, n, H, eps, ws[1].ffn_inp);
                    ck(cudaMemcpy(hidden_host.data() + (size_t) offset * H, ws[1].ffn_inp,
                                  (size_t) n * H * sizeof(float), cudaMemcpyDeviceToHost),
                       "capture output hidden");
                }
                offset += n;
            }
            if (compute_logits && logits_host) final_logits(last_n, logits_host);
            return;
        }

        struct Pipe {
            std::mutex m;
            std::condition_variable cv;
            bool ready[2] = {false, false};
            bool free[2] = {true, true};
            bool failed = false;
        } pipe;
        std::exception_ptr ep0, ep1;

        std::thread producer([&]() {
            try {
                cudaSetDevice(0);
                for (int c = 0; c < nchunks; ++c) {
                    const int slot = c & 1;
                    const int offset = c * opt.max_chunk;
                    const int n = std::min(opt.max_chunk, N - offset);
                    {
                        std::unique_lock<std::mutex> lk(pipe.m);
                        pipe.cv.wait(lk, [&]() { return pipe.failed || pipe.free[slot]; });
                        if (pipe.failed) return;
                        pipe.free[slot] = false;
                    }
                    ck(cudaMemcpy(ws[0].ids, ids + offset, (size_t) n * sizeof(int), cudaMemcpyHostToDevice), "copy ids");
                    embed_chunk(ws[0], ids + offset, n);
                    muse::rms_norm_f32(ws[0].x, nullptr, n, H, eps, ws[0].x);
                    dump_tensor(ws[0].x, (size_t) n * H * sizeof(float), "muse_embd_norm.bin");
                    run_layers(0, split, n, start_pos + offset);
                    ck(cudaDeviceSynchronize(), "stage0 sync");
                    if (capture_enabled) copy_capture_to_host(0, offset, n);
                    ck(cudaMemcpy(h_stage[slot], ws[0].x, (size_t) n * H * sizeof(float),
                                  cudaMemcpyDeviceToHost), "stage0 D2H");
                    {
                        std::lock_guard<std::mutex> lk(pipe.m);
                        if (pipe.failed) return;
                        pipe.ready[slot] = true;
                    }
                    pipe.cv.notify_all();
                }
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(pipe.m);
                    pipe.failed = true;
                }
                ep0 = std::current_exception();
                pipe.cv.notify_all();
            }
        });

        std::thread consumer([&]() {
            try {
                cudaSetDevice(1);
                for (int c = 0; c < nchunks; ++c) {
                    const int slot = c & 1;
                    const int offset = c * opt.max_chunk;
                    const int n = std::min(opt.max_chunk, N - offset);
                    {
                        std::unique_lock<std::mutex> lk(pipe.m);
                        pipe.cv.wait(lk, [&]() { return pipe.failed || pipe.ready[slot]; });
                        if (pipe.failed) return;
                        ck(cudaMemcpy(ws[1].x, h_stage[slot], (size_t) n * H * sizeof(float),
                                      cudaMemcpyHostToDevice), "stage1 H2D");
                        pipe.ready[slot] = false;
                        pipe.free[slot] = true;
                    }
                    pipe.cv.notify_all();
                    run_layers(split, n_layers, n, start_pos + offset);
                    ck(cudaDeviceSynchronize(), "stage1 sync");
                    if (capture_enabled) copy_capture_to_host(1, offset, n);
                    if (opt.capture_output_hidden) {
                        muse::rms_norm_f32(ws[1].x, d_out_norm, n, H, eps, ws[1].ffn_inp);
                        ck(cudaMemcpy(hidden_host.data() + (size_t) offset * H, ws[1].ffn_inp,
                                      (size_t) n * H * sizeof(float), cudaMemcpyDeviceToHost),
                           "capture output hidden");
                    }
                }
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(pipe.m);
                    pipe.failed = true;
                }
                ep1 = std::current_exception();
                pipe.cv.notify_all();
            }
        });

        producer.join();
        consumer.join();
        if (ep0) std::rethrow_exception(ep0);
        if (ep1) std::rethrow_exception(ep1);
        if (compute_logits && logits_host) final_logits(last_n, logits_host);
    }

    size_t swa_state_bytes() const {
        size_t total = 0;
        for (const auto & L : layers) {
            if (!L.is_swa) continue;
            const size_t bytes = (size_t) L.kv.capacity * L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
            total += 2ull * bytes;
        }
        return total;
    }

    size_t full_kv_row_bytes() const {
        size_t total = 0;
        for (const auto & L : layers) {
            if (L.is_swa) continue;
            total += 2ull * L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
        }
        return total;
    }

    size_t full_kv_state_bytes(int seq_len) const {
        if (seq_len <= 0) return 0;
        return (size_t) seq_len * full_kv_row_bytes();
    }

    void save_full_kv_rows(void * host, int host_rows, int gpu_start, int dst_row, int row_count) const {
        if (!host) throw std::runtime_error("save_full_kv_rows: null buffer");
        if (host_rows <= 0 || gpu_start < 0 || dst_row < 0 || row_count < 0 ||
            dst_row + row_count > host_rows) {
            throw std::runtime_error("save_full_kv_rows: bad range");
        }
        uint8_t * p = (uint8_t *) host;
        int prev_dev = 0;
        ck(cudaGetDevice(&prev_dev), "save full kv get device");
        for (const auto & L : layers) {
            if (L.is_swa) continue;
            const size_t stride = (size_t) L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
            const size_t seg = (size_t) host_rows * stride;
            const size_t goff = (size_t) gpu_start * stride;
            const size_t hoff = (size_t) dst_row * stride;
            const size_t bytes = (size_t) row_count * stride;
            if (bytes > 0) {
                if (gpu_start + row_count > L.kv.capacity) {
                    throw std::runtime_error("save_full_kv_rows: GPU range overflow");
                }
                cudaSetDevice(L.device);
                ck(cudaMemcpy(p + hoff, L.kv.k + goff, bytes, cudaMemcpyDeviceToHost), "save full K");
                ck(cudaMemcpy(p + seg + hoff, L.kv.v + goff, bytes, cudaMemcpyDeviceToHost), "save full V");
            }
            p += 2ull * seg;
        }
        for (int s = 0; s < 2; ++s) {
            cudaSetDevice(s);
            ck(cudaDeviceSynchronize(), "save full kv sync");
        }
        cudaSetDevice(prev_dev);
    }

    void restore_full_kv_rows(const void * host, int host_rows, int gpu_start, int src_row, int row_count) {
        if (!host) throw std::runtime_error("restore_full_kv_rows: null buffer");
        if (host_rows <= 0 || gpu_start < 0 || src_row < 0 || row_count < 0 ||
            src_row + row_count > host_rows) {
            throw std::runtime_error("restore_full_kv_rows: bad range");
        }
        const uint8_t * p = (const uint8_t *) host;
        int prev_dev = 0;
        ck(cudaGetDevice(&prev_dev), "restore full kv get device");
        for (const auto & L : layers) {
            if (L.is_swa) continue;
            const size_t stride = (size_t) L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
            const size_t seg = (size_t) host_rows * stride;
            const size_t goff = (size_t) gpu_start * stride;
            const size_t hoff = (size_t) src_row * stride;
            const size_t bytes = (size_t) row_count * stride;
            if (bytes > 0) {
                if (gpu_start + row_count > L.kv.capacity) {
                    throw std::runtime_error("restore_full_kv_rows: GPU range overflow");
                }
                cudaSetDevice(L.device);
                ck(cudaMemcpy(L.kv.k + goff, p + hoff, bytes, cudaMemcpyHostToDevice), "restore full K");
                ck(cudaMemcpy(L.kv.v + goff, p + seg + hoff, bytes, cudaMemcpyHostToDevice), "restore full V");
            }
            p += 2ull * seg;
        }
        for (int s = 0; s < 2; ++s) {
            cudaSetDevice(s);
            ck(cudaDeviceSynchronize(), "restore full kv sync");
        }
        cudaSetDevice(prev_dev);
    }

    void copy_full_kv_host_rows(const void * src, int src_rows, void * dst, int dst_rows,
                                int dst_row, int row_count) const {
        if (!src || !dst) throw std::runtime_error("copy_full_kv_host_rows: null buffer");
        if (src_rows <= 0 || dst_rows <= 0 || dst_row < 0 || row_count < 0 ||
            row_count > src_rows || dst_row + row_count > dst_rows) {
            throw std::runtime_error("copy_full_kv_host_rows: bad range");
        }
        const uint8_t * s = (const uint8_t *) src;
        uint8_t * d = (uint8_t *) dst;
        for (const auto & L : layers) {
            if (L.is_swa) continue;
            const size_t stride = (size_t) L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
            const size_t sseg = (size_t) src_rows * stride;
            const size_t dseg = (size_t) dst_rows * stride;
            const size_t bytes = (size_t) row_count * stride;
            if (bytes > 0) {
                std::memmove(d + (size_t) dst_row * stride, s, bytes);
                std::memmove(d + dseg + (size_t) dst_row * stride, s + sseg, bytes);
            }
            s += 2ull * sseg;
            d += 2ull * dseg;
        }
    }

    int swa_capacity() const {
        for (const auto & L : layers) {
            if (L.is_swa) return L.kv.capacity;
        }
        return 0;
    }

    size_t swa_rows_bytes(int rows) const {
        if (rows <= 0) return 0;
        size_t total = 0;
        for (const auto & L : layers) {
            if (!L.is_swa) continue;
            const size_t stride = (size_t) L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
            total += 2ull * (size_t) rows * stride;
        }
        return total;
    }

    void save_swa_state(void * host) const {
        if (!host) throw std::runtime_error("save_swa_state: null buffer");
        uint8_t * p = (uint8_t *) host;
        int prev_dev = 0;
        ck(cudaGetDevice(&prev_dev), "save swa get device");
        for (const auto & L : layers) {
            if (!L.is_swa) continue;
            const size_t bytes = (size_t) L.kv.capacity * L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
            cudaSetDevice(L.device);
            ck(cudaMemcpy(p, L.kv.k, bytes, cudaMemcpyDeviceToHost), "save swa K");
            p += bytes;
            ck(cudaMemcpy(p, L.kv.v, bytes, cudaMemcpyDeviceToHost), "save swa V");
            p += bytes;
        }
        for (int s = 0; s < 2; ++s) {
            cudaSetDevice(s);
            ck(cudaDeviceSynchronize(), "save swa sync");
        }
        cudaSetDevice(prev_dev);
    }

    void restore_swa_state(const void * host) {
        if (!host) throw std::runtime_error("restore_swa_state: null buffer");
        const uint8_t * p = (const uint8_t *) host;
        int prev_dev = 0;
        ck(cudaGetDevice(&prev_dev), "restore swa get device");
        for (const auto & L : layers) {
            if (!L.is_swa) continue;
            const size_t bytes = (size_t) L.kv.capacity * L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
            cudaSetDevice(L.device);
            ck(cudaMemcpy(L.kv.k, p, bytes, cudaMemcpyHostToDevice), "restore swa K");
            p += bytes;
            ck(cudaMemcpy(L.kv.v, p, bytes, cudaMemcpyHostToDevice), "restore swa V");
            p += bytes;
        }
        for (int s = 0; s < 2; ++s) {
            cudaSetDevice(s);
            ck(cudaDeviceSynchronize(), "restore swa sync");
        }
        cudaSetDevice(prev_dev);
    }

    bool init_swa_cache(int slots) {
        if (slots <= 0) return false;
        if (sw_cache.slots >= slots) return true;
        if (sw_cache.slots > 0) return false;
        size_t db[2] = {0, 0};
        for (const auto & L : layers) {
            if (!L.is_swa) continue;
            const size_t stride = (size_t) L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
            db[L.device] += 2ull * (size_t) L.kv.capacity * stride;
        }
        bool ok = true;
        for (int s = 0; s < 2 && ok; ++s) {
            sw_cache.buf[s].assign((size_t) slots, nullptr);
            cudaSetDevice(s);
            for (int k = 0; k < slots; ++k) {
                if (cudaMalloc(&sw_cache.buf[s][(size_t) k], db[s]) != cudaSuccess) {
                    cudaGetLastError();
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) {
            for (int s = 0; s < 2; ++s) {
                cudaSetDevice(s);
                for (uint8_t * p : sw_cache.buf[s]) if (p) cudaFree(p);
                sw_cache.buf[s].clear();
            }
            return false;
        }
        sw_cache.slots = slots;
        sw_cache.dev_bytes[0] = db[0];
        sw_cache.dev_bytes[1] = db[1];
        return true;
    }

    void save_swa_cache(int slot) const {
        if (slot < 0 || slot >= sw_cache.slots) throw std::runtime_error("save_swa_cache: bad slot");
        int prev_dev = 0;
        ck(cudaGetDevice(&prev_dev), "save swa cache get device");
        for (int s = 0; s < 2; ++s) {
            cudaSetDevice(s);
            uint8_t * base = sw_cache.buf[s][(size_t) slot];
            size_t off = 0;
            for (const auto & L : layers) {
                if (!L.is_swa || L.device != s) continue;
                const size_t stride = (size_t) L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
                const size_t bytes = (size_t) L.kv.capacity * stride;
                ck(cudaMemcpy(base + off, L.kv.k, bytes, cudaMemcpyDeviceToDevice), "sw cache K");
                off += bytes;
                ck(cudaMemcpy(base + off, L.kv.v, bytes, cudaMemcpyDeviceToDevice), "sw cache V");
                off += bytes;
            }
        }
        cudaSetDevice(prev_dev);
    }

    void restore_swa_cache(int slot) {
        if (slot < 0 || slot >= sw_cache.slots) throw std::runtime_error("restore_swa_cache: bad slot");
        int prev_dev = 0;
        ck(cudaGetDevice(&prev_dev), "restore swa cache get device");
        for (int s = 0; s < 2; ++s) {
            cudaSetDevice(s);
            const uint8_t * base = sw_cache.buf[s][(size_t) slot];
            size_t off = 0;
            for (const auto & L : layers) {
                if (!L.is_swa || L.device != s) continue;
                const size_t stride = (size_t) L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
                const size_t bytes = (size_t) L.kv.capacity * stride;
                ck(cudaMemcpy(L.kv.k, base + off, bytes, cudaMemcpyDeviceToDevice), "sw cache restore K");
                off += bytes;
                ck(cudaMemcpy(L.kv.v, base + off, bytes, cudaMemcpyDeviceToDevice), "sw cache restore V");
                off += bytes;
            }
        }
        cudaSetDevice(prev_dev);
    }

    void save_swa_rows(void * host, int slot_start, int rows) const {
        if (!host || rows <= 0 || slot_start < 0) {
            throw std::runtime_error("save_swa_rows: bad range");
        }
        uint8_t * p = (uint8_t *) host;
        int prev_dev = 0;
        ck(cudaGetDevice(&prev_dev), "save swa rows get device");
        for (const auto & L : layers) {
            if (!L.is_swa) continue;
            const size_t stride = (size_t) L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
            if (slot_start + rows > L.kv.capacity) {
                throw std::runtime_error("save_swa_rows: slot range overflow");
            }
            const size_t seg = (size_t) rows * stride;
            const size_t off = (size_t) slot_start * stride;
            cudaSetDevice(L.device);
            ck(cudaMemcpy(p, L.kv.k + off, seg, cudaMemcpyDeviceToHost), "save swa rows K");
            ck(cudaMemcpy(p + seg, L.kv.v + off, seg, cudaMemcpyDeviceToHost), "save swa rows V");
            p += 2ull * seg;
        }
        for (int s = 0; s < 2; ++s) {
            cudaSetDevice(s);
            ck(cudaDeviceSynchronize(), "save swa rows sync");
        }
        cudaSetDevice(prev_dev);
    }

    void wait_state_saves() {
        if (!async_state.init) return;
        int prev_dev = 0;
        ck(cudaGetDevice(&prev_dev), "wait swa async get device");
        for (int s = 0; s < 2; ++s) {
            if (!async_state.copy_stream[s]) continue;
            cudaSetDevice(s);
            ck(cudaStreamSynchronize(async_state.copy_stream[s]), "wait swa async stream");
        }
        async_state.cursor = 0;
        cudaSetDevice(prev_dev);
    }

    void begin_save_swa_rows_async(void * host, int slot_start, int rows) {
        if (!host || rows <= 0 || slot_start < 0) {
            throw std::runtime_error("begin_save_swa_rows_async: bad range");
        }
        if (!async_state.init || rows > async_state.rows_cap) init_async_state(rows);
        if (async_state.cursor >= 3) wait_state_saves();
        const int slot = async_state.cursor++;
        struct Seg {
            const LayerDev * L;
            size_t host_k, host_v, stage_k, stage_v, gpu_off, bytes;
        };
        std::vector<Seg> segs;
        size_t host_off = 0;
        size_t stage_off[2] = {0, 0};
        for (const auto & L : layers) {
            if (!L.is_swa) continue;
            const size_t stride = (size_t) L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
            if (slot_start + rows > L.kv.capacity) {
                throw std::runtime_error("begin_save_swa_rows_async: slot range overflow");
            }
            const size_t seg = (size_t) rows * stride;
            const int dev = L.device;
            Seg s;
            s.L = &L;
            s.host_k = host_off;
            s.host_v = host_off + seg;
            host_off += 2ull * seg;
            s.stage_k = stage_off[dev];
            s.stage_v = stage_off[dev] + seg;
            stage_off[dev] += 2ull * seg;
            s.gpu_off = (size_t) slot_start * stride;
            s.bytes = seg;
            segs.push_back(s);
        }
        uint8_t * h = (uint8_t *) host;
        int prev_dev = 0;
        ck(cudaGetDevice(&prev_dev), "begin save swa async get device");
        for (int dev = 0; dev < 2; ++dev) {
            if (stage_off[dev] == 0) continue;
            cudaSetDevice(dev);
            for (const auto & s : segs) {
                if (s.L->device != dev) continue;
                ck(cudaMemcpyAsync(async_state.stage[slot][dev] + s.stage_k,
                                   s.L->kv.k + s.gpu_off, s.bytes,
                                   cudaMemcpyDeviceToDevice, 0), "stage swa async K");
                ck(cudaMemcpyAsync(async_state.stage[slot][dev] + s.stage_v,
                                   s.L->kv.v + s.gpu_off, s.bytes,
                                   cudaMemcpyDeviceToDevice, 0), "stage swa async V");
            }
            ck(cudaEventRecord(async_state.ev[slot][dev], 0), "stage swa async event");
            ck(cudaStreamWaitEvent(async_state.copy_stream[dev], async_state.ev[slot][dev], 0),
               "stage swa async wait");
            for (const auto & s : segs) {
                if (s.L->device != dev) continue;
                ck(cudaMemcpyAsync(h + s.host_k,
                                   async_state.stage[slot][dev] + s.stage_k, s.bytes,
                                   cudaMemcpyDeviceToHost, async_state.copy_stream[dev]),
                   "save swa async K");
                ck(cudaMemcpyAsync(h + s.host_v,
                                   async_state.stage[slot][dev] + s.stage_v, s.bytes,
                                   cudaMemcpyDeviceToHost, async_state.copy_stream[dev]),
                   "save swa async V");
            }
        }
        cudaSetDevice(prev_dev);
    }

    void restore_swa_rows(const void * host, int slot_start, int rows) {
        if (!host || rows <= 0 || slot_start < 0) {
            throw std::runtime_error("restore_swa_rows: bad range");
        }
        const uint8_t * p = (const uint8_t *) host;
        int prev_dev = 0;
        ck(cudaGetDevice(&prev_dev), "restore swa rows get device");
        for (const auto & L : layers) {
            if (!L.is_swa) continue;
            const size_t stride = (size_t) L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
            if (slot_start + rows > L.kv.capacity) {
                throw std::runtime_error("restore_swa_rows: slot range overflow");
            }
            const size_t seg = (size_t) rows * stride;
            const size_t off = (size_t) slot_start * stride;
            cudaSetDevice(L.device);
            ck(cudaMemcpy(L.kv.k + off, p, seg, cudaMemcpyHostToDevice), "restore swa rows K");
            ck(cudaMemcpy(L.kv.v + off, p + seg, seg, cudaMemcpyHostToDevice), "restore swa rows V");
            p += 2ull * seg;
        }
        for (int s = 0; s < 2; ++s) {
            cudaSetDevice(s);
            ck(cudaDeviceSynchronize(), "restore swa rows sync");
        }
        cudaSetDevice(prev_dev);
    }

    void restore_swa_blocks(const void * const * hosts, const int * starts,
                            const int * rows, int nblocks) {
        if (nblocks <= 0) return;
        if (!hosts || !starts || !rows) throw std::runtime_error("restore_swa_blocks: null arg");
        std::vector<size_t> offs((size_t) nblocks, 0);
        int prev_dev = 0;
        ck(cudaGetDevice(&prev_dev), "restore swa blocks get device");
        for (const auto & L : layers) {
            if (!L.is_swa) continue;
            const size_t stride = (size_t) L.kv.n_kv_heads * (L.kv.head_dim / 32) * 34;
            cudaSetDevice(L.device);
            for (int b = 0; b < nblocks; ++b) {
                if (rows[b] <= 0 || starts[b] < 0 || starts[b] + rows[b] > L.kv.capacity) {
                    throw std::runtime_error("restore_swa_blocks: slot range overflow");
                }
                const size_t seg = (size_t) rows[b] * stride;
                const size_t off = (size_t) starts[b] * stride;
                const uint8_t * hp = (const uint8_t *) hosts[b] + offs[(size_t) b];
                ck(cudaMemcpy(L.kv.k + off, hp, seg, cudaMemcpyHostToDevice), "restore swa blocks K");
                ck(cudaMemcpy(L.kv.v + off, hp + seg, seg, cudaMemcpyHostToDevice), "restore swa blocks V");
                offs[(size_t) b] += 2ull * seg;
            }
        }
        for (int s = 0; s < 2; ++s) {
            cudaSetDevice(s);
            ck(cudaDeviceSynchronize(), "restore swa blocks sync");
        }
        cudaSetDevice(prev_dev);
    }

    int capture_feature_stride() const {
        return (int) (cap_layers.size() * (size_t) H);
    }

    void setup_decode_weight_cache() {
        if (!decode_mode || weight_cache_ready) return;
        if (const char * e = std::getenv("MUSE_DECODE_WEIGHT_CACHE")) {
            if (std::atoi(e) == 0) return;
        }
        setup_weight_cache();
    }
};

MuseEngine::MuseEngine(const std::string & model_path, const MuseEngineOptions & opt)
    : impl_(new Impl(model_path, opt)) {}
MuseEngine::~MuseEngine() = default;
int MuseEngine::n_layers() const { return impl_->n_layers; }
int MuseEngine::n_vocab() const { return impl_->n_vocab; }
void MuseEngine::prefill(const int * ids, int N, int start_pos, bool compute_logits, float * logits_host) {
    impl_->prefill(ids, N, start_pos, compute_logits, logits_host);
}
void MuseEngine::nll_last_chunk(const int * targets, int n_rows, float * nll_host) {
    impl_->nll_last_chunk(targets, n_rows, nll_host);
}
void MuseEngine::logits_last_chunk(int n_rows, float * logits_host) {
    impl_->logits_last_chunk(n_rows, logits_host);
}
const float * MuseEngine::captured_features() const { return impl_->cap_host.data(); }
int MuseEngine::captured_tokens() const { return impl_->cap_tokens; }
int MuseEngine::capture_layers_count() const { return (int) impl_->cap_layers.size(); }
const float * MuseEngine::captured_hidden() const { return impl_->hidden_host.data(); }
int MuseEngine::captured_hidden_rows() const { return impl_->hidden_rows; }
void MuseEngine::preload_head_split() { impl_->ensure_head_split(); }
void MuseEngine::setup_decode_weight_cache() { impl_->setup_decode_weight_cache(); }
void MuseEngine::set_capture_enabled(bool enabled) { impl_->capture_enabled = enabled; }
size_t MuseEngine::swa_state_bytes() const { return impl_->swa_state_bytes(); }
int MuseEngine::swa_capacity() const { return impl_->swa_capacity(); }
size_t MuseEngine::swa_rows_bytes(int rows) const { return impl_->swa_rows_bytes(rows); }
void MuseEngine::save_swa_state(void * host) const { impl_->save_swa_state(host); }
void MuseEngine::restore_swa_state(const void * host) { impl_->restore_swa_state(host); }
void MuseEngine::save_swa_rows(void * host, int slot_start, int rows) const {
    impl_->save_swa_rows(host, slot_start, rows);
}
void MuseEngine::begin_save_swa_rows_async(void * host, int slot_start, int rows) {
    impl_->begin_save_swa_rows_async(host, slot_start, rows);
}
void MuseEngine::wait_state_saves() { impl_->wait_state_saves(); }
bool MuseEngine::init_swa_cache(int slots) { return impl_->init_swa_cache(slots); }
void MuseEngine::save_swa_cache(int slot) const { impl_->save_swa_cache(slot); }
void MuseEngine::restore_swa_cache(int slot) { impl_->restore_swa_cache(slot); }
void MuseEngine::restore_swa_rows(const void * host, int slot_start, int rows) {
    impl_->restore_swa_rows(host, slot_start, rows);
}
void MuseEngine::restore_swa_blocks(const void * const * hosts, const int * starts,
                                    const int * rows, int nblocks) {
    impl_->restore_swa_blocks(hosts, starts, rows, nblocks);
}
size_t MuseEngine::full_kv_row_bytes() const { return impl_->full_kv_row_bytes(); }
size_t MuseEngine::full_kv_state_bytes(int rows) const { return impl_->full_kv_state_bytes(rows); }
void MuseEngine::save_full_kv_rows(void * host, int host_rows, int gpu_start, int dst_row, int row_count) const {
    impl_->save_full_kv_rows(host, host_rows, gpu_start, dst_row, row_count);
}
void MuseEngine::restore_full_kv_rows(const void * host, int host_rows, int gpu_start, int src_row, int row_count) {
    impl_->restore_full_kv_rows(host, host_rows, gpu_start, src_row, row_count);
}
void MuseEngine::copy_full_kv_host_rows(const void * src, int src_rows, void * dst, int dst_rows,
                                        int dst_row, int row_count) const {
    impl_->copy_full_kv_host_rows(src, src_rows, dst, dst_rows, dst_row, row_count);
}
int MuseEngine::capture_feature_stride() const { return impl_->capture_feature_stride(); }
void MuseEngine::embedding_rows_into(const int * ids, int n, float * out_dev) {
    impl_->embedding_rows_into(ids, n, out_dev);
}
void MuseEngine::head_logits_from_host(const float * hidden_host, int rows, float * logits_host, bool apply_target_transform) {
    impl_->head_logits_from_host(hidden_host, rows, logits_host, apply_target_transform);
}
void MuseEngine::head_topk_from_host(const float * hidden_host, int rows, int k, int * ids_host, float * vals_host) {
    impl_->head_topk_from_host(hidden_host, rows, k, ids_host, vals_host);
}
void MuseEngine::verify_argmax_last_chunk(int rows, int * ids_host) {
    impl_->verify_argmax_last_chunk(rows, ids_host);
}
