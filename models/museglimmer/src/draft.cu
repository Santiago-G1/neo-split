// Project Muse: DFlash2 draft model implementation.
#include "draft.h"
#include "engine.h"
#include "gguf.h"
#include "prefill_gemm.h"
#include "ops.h"
#include "attn.h"
#include "gemm_f32.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <sys/stat.h>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <cstdio>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

using namespace muse;

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void ckb(cublasStatus_t s, const char * what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cublas error " + std::to_string((int) s));
}

float bf16_to_f32(uint16_t v) {
    uint32_t u = (uint32_t) v << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<float> bf16_to_f32_vec(const uint8_t * data, size_t n) {
    std::vector<float> out(n);
    const uint16_t * p = (const uint16_t *) data;
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
    return out;
}

__global__ void k_draft_conv(const float * hidden, const float * dyn, const float * base, float * out,
                             int tokens, int H, int side) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tokens * H) return;
    const int t = idx / H;
    const int h = idx - t * H;
    const int group = h / 16;
    float res = 0.f;
    for (int tap = 0; tap < 2; ++tap) {
        float src = (tap == 0) ? hidden[idx] : (t > 0 ? hidden[(size_t) (t - 1) * H + h] : 0.f);
        const float w = dyn[(size_t) t * 1664 + (size_t) side * 832 + tap * 416 + group]
                      + base[((size_t) side * 2 + tap) * H + h];
        res += src * w;
    }
    out[idx] = res;
}

struct TopItem { float v; int id; };
struct TopCmp {
    bool operator()(const TopItem & a, const TopItem & b) const {
        if (a.v != b.v) return a.v > b.v; // min-heap by logit
        return a.id > b.id;
    }
};

} // namespace

struct DFlashDraft::Impl {
    struct LayerW {
        uint8_t * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr;
        uint8_t * gate = nullptr, * up = nullptr, * down = nullptr;
        float * attn_norm = nullptr, * ffn_norm = nullptr;
        float * q_norm = nullptr, * k_norm = nullptr;
        float * attn_conv_base = nullptr, * ffn_conv_base = nullptr;
        float * attn_conv_proj = nullptr, * ffn_conv_proj = nullptr;
    };

    GGUF gguf;
    MuseEngine * target;
    int n_layer = 0, H = 0, FFN = 0, n_head = 0, n_kv = 0, head_dim = 128;
    int window = 2048, block_size = 16, conv_kernel = 2, conv_group = 16;
    int selector_rank = 256, selector_top_k = 16, mask_token = 201818;
    int max_ctx = 0, max_chunk = 0, draft_chunk = 16;
    bool precise = false;
    std::string dump_dir;
    bool dump_on = false;
    float * wf32 = nullptr;
    int vocab = 0, q_dim = 0, kv_dim = 0;
    float eps = 1e-5f, freq_base = 500000.f;

    uint8_t * fc = nullptr;
    float * enc_norm = nullptr, * out_norm = nullptr, * selector_hidden = nullptr;
    const uint8_t * selector_prev = nullptr, * selector_next = nullptr;
    std::vector<uint8_t> selector_prev_buf, selector_next_buf;
    LayerW L[8];

    KVCacheView views[8];
    uint8_t * kcache[8] = {}, * vcache[8] = {};
    int capacity = 0;
    size_t kv_bytes = 0;
    struct AsyncState {
        bool init = false;
        int rows_cap = 0;
        int cursor = 0;
        cudaStream_t copy_stream = nullptr;
        cudaEvent_t ev[3] = {};
        uint8_t * stage[3] = {};
    };
    AsyncState async_state;
    struct KvHotCache {
        int slots = 0;
        size_t slot_bytes = 0;
        std::vector<uint8_t *> buf;
    };
    KvHotCache kv_cache;

    // Work buffers (GPU0)
    float * feat = nullptr;
    float * x = nullptr, * x2 = nullptr, * norm = nullptr, * norm2 = nullptr;
    float * conv = nullptr, * cur = nullptr, * cur2 = nullptr, * ffn_inp = nullptr;
    float * q = nullptr, * attn_out = nullptr, * k = nullptr, * v = nullptr, * qkv = nullptr;
    float * gate = nullptr, * up = nullptr, * glu = nullptr, * ffn_out = nullptr, * gu = nullptr;
    float * dyn = nullptr, * sel_gate = nullptr;
    void * xh = nullptr;
    float * sinv = nullptr, * xs16 = nullptr;
    std::vector<float> norm_host, gate_host, logits_host;

    cublasHandle_t handle = nullptr;

    Impl(const std::string & path, MuseEngine & tgt, int mc_ctx, int mc_chunk)
        : gguf(path), target(&tgt), max_ctx(mc_ctx), max_chunk(mc_chunk) {
        cudaSetDevice(0);
        if (const char * e = std::getenv("MUSE_DRAFT_DUMP")) { dump_dir = e; dump_on = !dump_dir.empty(); }
        const std::string * arch = gguf.get_str("general.architecture");
        if (!arch || *arch != "dflash") throw std::runtime_error("draft: not a dflash model");
        n_layer = (int) gguf.get_int("dflash.block_count");
        H = (int) gguf.get_int("dflash.embedding_length");
        FFN = (int) gguf.get_int("dflash.feed_forward_length");
        n_head = (int) gguf.get_int("dflash.attention.head_count");
        n_kv = (int) gguf.get_int("dflash.attention.head_count_kv");
        head_dim = (int) gguf.get_int("dflash.attention.key_length");
        window = (int) gguf.get_int("dflash.attention.sliding_window", 2048);
        block_size = (int) gguf.get_int("dflash.block_size", 16);
        conv_kernel = (int) gguf.get_int("dflash.conv_kernel_size", 2);
        conv_group = (int) gguf.get_int("dflash.conv_group_size", 16);
        selector_rank = (int) gguf.get_int("dflash.selector_rank", 256);
        selector_top_k = (int) gguf.get_int("dflash.selector_top_k", 16);
        eps = (float) gguf.get_float("dflash.attention.layer_norm_rms_epsilon", 1e-5);
        freq_base = (float) gguf.get_float("dflash.rope.freq_base", 500000.0);
        mask_token = (int) gguf.get_int("tokenizer.ggml.mask_token_id", 201818);
        if (conv_kernel != 2 || conv_group != 16 || selector_top_k != 16 || block_size < 2) {
            throw std::runtime_error("draft: unsupported DFlash2 geometry");
        }
        if (n_head != 32 || n_kv != 8 || head_dim != 128 || selector_rank != 256) {
            throw std::runtime_error("draft: unexpected DFlash2 head geometry");
        }
        q_dim = n_head * head_dim;
        kv_dim = n_kv * head_dim;
        vocab = target->n_vocab();
        if (const char * e = std::getenv("MUSE_DRAFT_PRECISE"); e && std::atoi(e) != 0) precise = true;
        if (precise) wf32 = alloc<float>((size_t) 1024 * 5 * H);

        fc = upload_q4("fc.weight");
        enc_norm = upload_f32("enc.output_norm.weight");
        out_norm = upload_f32("output_norm.weight");
        selector_hidden = upload_bf16_f32("selector_hidden.weight");
        {
            const muse::Tensor & tp = gguf.need("selector_predecessor.weight");
            const muse::Tensor & tn = gguf.need("selector_successor.weight");
            selector_prev_buf.assign(tp.data, tp.data + tp.nbytes);
            selector_next_buf.assign(tn.data, tn.data + tn.nbytes);
            selector_prev = selector_prev_buf.data();
            selector_next = selector_next_buf.data();
        }
        for (int i = 0; i < n_layer; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            {
                const muse::Tensor & tq = gguf.need(p + "attn_q.weight");
                const muse::Tensor & tk = gguf.need(p + "attn_k.weight");
                const muse::Tensor & tv = gguf.need(p + "attn_v.weight");
                if (tq.type != 12 || tk.type != 12 || tv.type != 12) {
                    throw std::runtime_error("draft: expected Q4_K attn_q/k/v " + p);
                }
                uint8_t * d = nullptr;
                ck(cudaMalloc(&d, tq.nbytes + tk.nbytes + tv.nbytes), "draft Q4 qkv upload");
                ck(cudaMemcpy(d, tq.data, tq.nbytes, cudaMemcpyHostToDevice), "draft copy q");
                ck(cudaMemcpy(d + tq.nbytes, tk.data, tk.nbytes, cudaMemcpyHostToDevice), "draft copy k");
                ck(cudaMemcpy(d + tq.nbytes + tk.nbytes, tv.data, tv.nbytes, cudaMemcpyHostToDevice),
                   "draft copy v");
                L[i].wq = d;
                L[i].wk = d + tq.nbytes;
                L[i].wv = d + tq.nbytes + tk.nbytes;
            }
            L[i].wo = upload_q4(p + "attn_output.weight");
            {
                const muse::Tensor & tg = gguf.need(p + "ffn_gate.weight");
                const muse::Tensor & tu = gguf.need(p + "ffn_up.weight");
                if (tg.type != 12 || tu.type != 12) throw std::runtime_error("draft: expected Q4_K ffn_gate/up " + p);
                uint8_t * d = nullptr;
                ck(cudaMalloc(&d, tg.nbytes + tu.nbytes), "draft Q4 gu upload");
                ck(cudaMemcpy(d, tg.data, tg.nbytes, cudaMemcpyHostToDevice), "draft copy ffn_gate");
                ck(cudaMemcpy(d + tg.nbytes, tu.data, tu.nbytes, cudaMemcpyHostToDevice), "draft copy ffn_up");
                L[i].gate = d;
                L[i].up = d + tg.nbytes;
            }
            L[i].down = upload_q4(p + "ffn_down.weight");
            L[i].attn_norm = upload_f32(p + "attn_norm.weight");
            L[i].ffn_norm = upload_f32(p + "ffn_norm.weight");
            L[i].q_norm = upload_f32(p + "attn_q_norm.weight");
            L[i].k_norm = upload_f32(p + "attn_k_norm.weight");
            L[i].attn_conv_base = upload_f32(p + "attn_conv_base");
            L[i].ffn_conv_base = upload_f32(p + "ffn_conv_base");
            L[i].attn_conv_proj = upload_bf16_f32(p + "attn_conv_proj.weight");
            L[i].ffn_conv_proj = upload_bf16_f32(p + "ffn_conv_proj.weight");
        }

        capacity = window + std::max(draft_chunk, block_size);
        kv_bytes = (size_t) capacity * n_kv * 4 * 34;
        for (int i = 0; i < n_layer; ++i) {
            ck(cudaMalloc(&kcache[i], kv_bytes), "draft kcache");
            ck(cudaMalloc(&vcache[i], kv_bytes), "draft vcache");
            views[i] = KVCacheView{kcache[i], vcache[i], capacity, n_kv, head_dim, true};
        }

        const int R = draft_chunk;
        feat = alloc<float>((size_t) R * 5 * H);
        x = alloc<float>((size_t) R * H);
        x2 = alloc<float>((size_t) R * H);
        norm = alloc<float>((size_t) R * H);
        norm2 = alloc<float>((size_t) R * H);
        conv = alloc<float>((size_t) R * H);
        cur = alloc<float>((size_t) R * H);
        cur2 = alloc<float>((size_t) R * H);
        ffn_inp = alloc<float>((size_t) R * H);
        q = alloc<float>((size_t) R * q_dim);
        attn_out = alloc<float>((size_t) R * q_dim);
        k = alloc<float>((size_t) R * kv_dim);
        v = alloc<float>((size_t) R * kv_dim);
        qkv = alloc<float>((size_t) R * (q_dim + 2 * kv_dim));
        gate = alloc<float>((size_t) R * FFN);
        up = alloc<float>((size_t) R * FFN);
        glu = alloc<float>((size_t) R * FFN);
        ffn_out = alloc<float>((size_t) R * H);
        gu = alloc<float>((size_t) R * 2 * FFN);
        dyn = alloc<float>((size_t) R * 1664);
        sel_gate = alloc<float>((size_t) R * selector_rank);
        ck(cudaMalloc(&xh, (size_t) R * 5 * H * 2), "draft xh");
        sinv = alloc<float>((size_t) R * (5 * H / 256));
        xs16 = alloc<float>((size_t) R * (5 * H / 16));
        norm_host.resize((size_t) R * H);
        gate_host.resize((size_t) R * selector_rank);
        logits_host.resize((size_t) block_size * vocab);
        ckb(cublasCreate(&handle), "cublasCreate draft");
        cublasSetStream(handle, 0);
    }

    void free_async_state() {
        if (!async_state.init) return;
        cudaSetDevice(0);
        if (async_state.copy_stream) {
            cudaStreamSynchronize(async_state.copy_stream);
            cudaStreamDestroy(async_state.copy_stream);
        }
        for (int k = 0; k < 3; ++k) {
            if (async_state.ev[k]) cudaEventDestroy(async_state.ev[k]);
            if (async_state.stage[k]) cudaFree(async_state.stage[k]);
            async_state.ev[k] = nullptr;
            async_state.stage[k] = nullptr;
        }
        async_state.init = false;
        async_state.rows_cap = 0;
        async_state.cursor = 0;
        async_state.copy_stream = nullptr;
    }

    void init_async_state(int max_rows) {
        if (async_state.init && max_rows <= async_state.rows_cap) return;
        if (async_state.init) {
            wait_kv_saves();
            free_async_state();
        }
        async_state.rows_cap = max_rows;
        cudaSetDevice(0);
        ck(cudaStreamCreateWithFlags(&async_state.copy_stream, cudaStreamNonBlocking),
           "draft async stream");
        for (int k = 0; k < 3; ++k) {
            ck(cudaEventCreateWithFlags(&async_state.ev[k], cudaEventDisableTiming),
               "draft async event");
        }
        const size_t stride = (size_t) n_kv * 4 * 34;
        const size_t bytes = (size_t) n_layer * 2 * (size_t) max_rows * stride;
        for (int k = 0; k < 3; ++k) {
            ck(cudaMalloc(&async_state.stage[k], bytes), "draft async stage");
        }
        async_state.init = true;
    }

    bool init_kv_cache(int slots) {
        if (slots <= 0) return false;
        if (kv_cache.slots >= slots) return true;
        if (kv_cache.slots > 0) return false;
        cudaSetDevice(0);
        const size_t bytes = state_bytes();
        kv_cache.buf.assign((size_t) slots, nullptr);
        for (int k = 0; k < slots; ++k) {
            if (cudaMalloc(&kv_cache.buf[(size_t) k], bytes) != cudaSuccess) {
                cudaGetLastError();
                for (uint8_t * p : kv_cache.buf) if (p) cudaFree(p);
                kv_cache.buf.clear();
                return false;
            }
        }
        kv_cache.slots = slots;
        kv_cache.slot_bytes = bytes;
        return true;
    }

    void save_kv_cache(int slot) const {
        if (slot < 0 || slot >= kv_cache.slots) throw std::runtime_error("draft: bad save_kv_cache slot");
        cudaSetDevice(0);
        uint8_t * base = kv_cache.buf[(size_t) slot];
        for (int i = 0; i < n_layer; ++i) {
            const size_t off = (size_t) i * 2 * kv_bytes;
            ck(cudaMemcpy(base + off, kcache[i], kv_bytes, cudaMemcpyDeviceToDevice), "draft cache K");
            ck(cudaMemcpy(base + off + kv_bytes, vcache[i], kv_bytes, cudaMemcpyDeviceToDevice), "draft cache V");
        }
    }

    void restore_kv_cache(int slot) {
        if (slot < 0 || slot >= kv_cache.slots) throw std::runtime_error("draft: bad restore_kv_cache slot");
        cudaSetDevice(0);
        const uint8_t * base = kv_cache.buf[(size_t) slot];
        for (int i = 0; i < n_layer; ++i) {
            const size_t off = (size_t) i * 2 * kv_bytes;
            ck(cudaMemcpy(kcache[i], base + off, kv_bytes, cudaMemcpyDeviceToDevice), "draft cache restore K");
            ck(cudaMemcpy(vcache[i], base + off + kv_bytes, kv_bytes, cudaMemcpyDeviceToDevice), "draft cache restore V");
        }
    }

    ~Impl() {
        free_async_state();
        cudaSetDevice(0);
        for (uint8_t * p : kv_cache.buf) if (p) cudaFree(p);
        kv_cache.buf.clear();
        kv_cache.slots = 0;
        for (int i = 0; i < n_layer; ++i) {
            if (kcache[i]) cudaFree(kcache[i]);
            if (vcache[i]) cudaFree(vcache[i]);
        }
        if (handle) cublasDestroy(handle);
    }

    template <typename T>
    T * alloc(size_t n) {
        T * p = nullptr;
        ck(cudaMalloc(&p, n * sizeof(T)), "draft alloc");
        return p;
    }

    uint8_t * upload_q4(const std::string & name) {
        const muse::Tensor & t = gguf.need(name);
        if (t.type != 12) throw std::runtime_error("draft: expected Q4_K " + name);
        uint8_t * d = nullptr;
        ck(cudaMalloc(&d, t.nbytes), "draft Q4 upload");
        ck(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice), "draft Q4 copy");
        return d;
    }

    float * upload_f32(const std::string & name) {
        const muse::Tensor & t = gguf.need(name);
        if (t.type != 0) throw std::runtime_error("draft: expected F32 " + name);
        float * d = nullptr;
        ck(cudaMalloc(&d, t.nbytes), "draft F32 upload");
        ck(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice), "draft F32 copy");
        return d;
    }

    float * upload_bf16_f32(const std::string & name) {
        const muse::Tensor & t = gguf.need(name);
        if (t.type != 30) throw std::runtime_error("draft: expected BF16 " + name);
        auto f = bf16_to_f32_vec(t.data, t.nbytes / 2);
        float * d = nullptr;
        ck(cudaMalloc(&d, f.size() * sizeof(float)), "draft BF16 upload");
        ck(cudaMemcpy(d, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice), "draft BF16 copy");
        return d;
    }

    void gemm_f32_wt(const float * W, int M, int K, const float * X, int N, float * Y) {
        const float alpha = 1.f, beta = 0.f;
        ckb(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, W, K, X, K, &beta, Y, M),
            "draft f32 gemm");
    }

    void dump_f(const std::string & name, const float * p, size_t n, bool device) {
        if (!dump_on) return;
        std::vector<float> tmp;
        if (device) {
            tmp.resize(n);
            ck(cudaMemcpy(tmp.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost), "draft dump");
            p = tmp.data();
        }
        const std::string path = dump_dir + "/" + name + ".bin";
        struct stat st;
        if (stat(path.c_str(), &st) == 0) return;
        FILE * f = std::fopen(path.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "draft dump open failed: %s\n", path.c_str()); return; }
        std::fwrite(p, sizeof(float), n, f);
        std::fclose(f);
    }

    void prepare(const float * X, int rows, int K) {
        muse::prepare_activations(X, rows, K, xh, sinv, xs16);
    }
    void q4_linear_prepared(const uint8_t * W, int M, int K, int rows, float * Y) {
        muse::gemm_q4k_h2_prepared(W, M, K, xh, sinv, xs16, rows, Y, false);
    }
    void q4_linear(const uint8_t * W, int M, int K, const float * X, int rows, float * Y) {
        if (precise) {
            muse::gemm_q4k_sgemm_tiled(W, M, K, X, rows, Y, wf32, 1024, M);
        } else {
            prepare(X, rows, K);
            q4_linear_prepared(W, M, K, rows, Y);
        }
    }

    void run_conv(const float * hidden, const float * dynamic, const float * base, int side,
              int tokens, float * out) {
        const int n = tokens * H;
        k_draft_conv<<<(n + 255) / 256, 256>>>(hidden, dynamic, base, out, tokens, H, side);
        ck(cudaGetLastError(), "draft conv");
    }

    void inject_chunk(const float * feat_host, int rows, int start_pos) {
        cudaSetDevice(0);
        ck(cudaMemcpy(feat, feat_host, (size_t) rows * 5 * H * sizeof(float), cudaMemcpyHostToDevice),
           "draft feature copy");
        q4_linear(fc, H, 5 * H, feat, rows, cur);
        dump_f("fc_out", cur, (size_t) rows * H, true);
        muse::rms_norm_f32(cur, enc_norm, rows, H, eps, norm);
        dump_f("enc_norm_out", norm, (size_t) rows * H, true);
        for (int il = 0; il < n_layer; ++il) {
            if (precise) {
                q4_linear(L[il].wk, kv_dim, H, norm, rows, k);
                q4_linear(L[il].wv, kv_dim, H, norm, rows, v);
            } else {
                prepare(norm, rows, H);
                q4_linear_prepared(L[il].wk, kv_dim, H, rows, k);
                q4_linear_prepared(L[il].wv, kv_dim, H, rows, v);
            }
            muse::rms_norm_heads_f32(k, L[il].k_norm, rows, n_kv, head_dim, eps, k);
            muse::rope_neox_f32(k, rows, n_kv, head_dim, head_dim, start_pos, freq_base);
            dump_f("Kcur_injected-" + std::to_string(il), k, (size_t) rows * kv_dim, true);
            dump_f("Vcur_injected-" + std::to_string(il), v, (size_t) rows * kv_dim, true);
            muse::kv_cache_store(views[il], k, v, rows, start_pos);
        }
        ck(cudaDeviceSynchronize(), "draft inject sync");
    }

    size_t state_bytes() const { return (size_t) n_layer * (size_t) 2 * kv_bytes; }

    int state_capacity() const { return capacity; }

    size_t rows_bytes(int rows) const {
        if (rows <= 0) return 0;
        return (size_t) n_layer * (size_t) 2 * (size_t) rows * n_kv * 4 * 34;
    }

    void save_rows(uint8_t * host, int slot_start, int rows) const {
        if (!host || rows <= 0 || slot_start < 0 || slot_start + rows > capacity) {
            throw std::runtime_error("draft: bad save_rows range");
        }
        cudaSetDevice(0);
        const size_t stride = (size_t) n_kv * 4 * 34;
        const size_t seg = (size_t) rows * stride;
        const size_t off = (size_t) slot_start * stride;
        uint8_t * p = host;
        for (int i = 0; i < n_layer; ++i) {
            ck(cudaMemcpy(p, kcache[i] + off, seg, cudaMemcpyDeviceToHost), "draft save rows k");
            ck(cudaMemcpy(p + seg, vcache[i] + off, seg, cudaMemcpyDeviceToHost), "draft save rows v");
            p += 2ull * seg;
        }
        ck(cudaDeviceSynchronize(), "draft save rows sync");
    }

    void wait_kv_saves() {
        if (!async_state.init || !async_state.copy_stream) return;
        cudaSetDevice(0);
        ck(cudaStreamSynchronize(async_state.copy_stream), "draft wait async stream");
        async_state.cursor = 0;
    }

    void begin_save_rows_async(uint8_t * host, int slot_start, int rows) {
        if (!host || rows <= 0 || slot_start < 0 || slot_start + rows > capacity) {
            throw std::runtime_error("draft: bad save_rows_async range");
        }
        if (!async_state.init || rows > async_state.rows_cap) init_async_state(rows);
        if (async_state.cursor >= 3) wait_kv_saves();
        const int slot = async_state.cursor++;
        cudaSetDevice(0);
        const size_t stride = (size_t) n_kv * 4 * 34;
        const size_t seg = (size_t) rows * stride;
        const size_t off = (size_t) slot_start * stride;
        for (int i = 0; i < n_layer; ++i) {
            uint8_t * sp = async_state.stage[slot] + (size_t) i * 2 * seg;
            ck(cudaMemcpyAsync(sp, kcache[i] + off, seg, cudaMemcpyDeviceToDevice, 0),
               "draft stage k async");
            ck(cudaMemcpyAsync(sp + seg, vcache[i] + off, seg, cudaMemcpyDeviceToDevice, 0),
               "draft stage v async");
        }
        ck(cudaEventRecord(async_state.ev[slot], 0), "draft async event");
        ck(cudaStreamWaitEvent(async_state.copy_stream, async_state.ev[slot], 0),
           "draft async wait");
        for (int i = 0; i < n_layer; ++i) {
            const uint8_t * sp = async_state.stage[slot] + (size_t) i * 2 * seg;
            uint8_t * hp = host + (size_t) i * 2 * seg;
            ck(cudaMemcpyAsync(hp, sp, seg, cudaMemcpyDeviceToHost,
                               async_state.copy_stream), "draft save k async");
            ck(cudaMemcpyAsync(hp + seg, sp + seg, seg, cudaMemcpyDeviceToHost,
                               async_state.copy_stream), "draft save v async");
        }
    }

    void restore_rows(const uint8_t * host, int slot_start, int rows) {
        if (!host || rows <= 0 || slot_start < 0 || slot_start + rows > capacity) {
            throw std::runtime_error("draft: bad restore_rows range");
        }
        cudaSetDevice(0);
        const size_t stride = (size_t) n_kv * 4 * 34;
        const size_t seg = (size_t) rows * stride;
        const size_t off = (size_t) slot_start * stride;
        const uint8_t * p = host;
        for (int i = 0; i < n_layer; ++i) {
            ck(cudaMemcpy(kcache[i] + off, p, seg, cudaMemcpyHostToDevice), "draft restore rows k");
            ck(cudaMemcpy(vcache[i] + off, p + seg, seg, cudaMemcpyHostToDevice), "draft restore rows v");
            p += 2ull * seg;
        }
        ck(cudaDeviceSynchronize(), "draft restore rows sync");
    }

    void restore_blocks(const uint8_t * const * hosts, const int * starts,
                        const int * rows, int nblocks) {
        if (nblocks <= 0) return;
        if (!hosts || !starts || !rows) throw std::runtime_error("draft: restore_blocks null arg");
        cudaSetDevice(0);
        const size_t stride = (size_t) n_kv * 4 * 34;
        std::vector<size_t> offs((size_t) nblocks, 0);
        for (int i = 0; i < n_layer; ++i) {
            for (int b = 0; b < nblocks; ++b) {
                if (rows[b] <= 0 || starts[b] < 0 || starts[b] + rows[b] > capacity) {
                    throw std::runtime_error("draft: restore_blocks range overflow");
                }
                const size_t seg = (size_t) rows[b] * stride;
                const size_t off = (size_t) starts[b] * stride;
                const uint8_t * hp = hosts[b] + offs[(size_t) b];
                ck(cudaMemcpy(kcache[i] + off, hp, seg, cudaMemcpyHostToDevice), "draft restore blocks k");
                ck(cudaMemcpy(vcache[i] + off, hp + seg, seg, cudaMemcpyHostToDevice), "draft restore blocks v");
                offs[(size_t) b] += 2ull * seg;
            }
        }
        ck(cudaDeviceSynchronize(), "draft restore blocks sync");
    }

    void save_state(uint8_t * host) const {
        cudaSetDevice(0);
        size_t off = 0;
        for (int i = 0; i < n_layer; ++i) {
            ck(cudaMemcpy(host + off, kcache[i], kv_bytes, cudaMemcpyDeviceToHost), "draft save k");
            off += kv_bytes;
            ck(cudaMemcpy(host + off, vcache[i], kv_bytes, cudaMemcpyDeviceToHost), "draft save v");
            off += kv_bytes;
        }
        ck(cudaDeviceSynchronize(), "draft save kv sync");
    }

    void restore_state(const uint8_t * host) {
        cudaSetDevice(0);
        size_t off = 0;
        for (int i = 0; i < n_layer; ++i) {
            ck(cudaMemcpy(kcache[i], host + off, kv_bytes, cudaMemcpyHostToDevice), "draft restore k");
            off += kv_bytes;
            ck(cudaMemcpy(vcache[i], host + off, kv_bytes, cudaMemcpyHostToDevice), "draft restore v");
            off += kv_bytes;
        }
        ck(cudaDeviceSynchronize(), "draft restore kv sync");
    }

    void draft_forward(const int * ids, int tokens, int pos0) {
        cudaSetDevice(0);
        const bool prof = std::getenv("MUSE_DRAFT_PROFILE") != nullptr;
        const auto tf0 = std::chrono::steady_clock::now();
        target->embedding_rows_into(ids, tokens, x);
        dump_f("inp_noise_embd", x, (size_t) tokens * H, true);
        if (prof) ck(cudaDeviceSynchronize(), "draft prof embed");
        const auto tf1 = std::chrono::steady_clock::now();
        float * x_in = x, * x_out = x2;
        for (int il = 0; il < n_layer; ++il) {
            const LayerW & lw = L[il];
            const auto tl0 = std::chrono::steady_clock::now();
            muse::rms_norm_f32(x_in, lw.attn_norm, tokens, H, eps, norm);
            dump_f("noise_norm-" + std::to_string(il), norm, (size_t) tokens * H, true);
            gemm_f32_wt(lw.attn_conv_proj, 1664, H, norm, tokens, dyn);
            run_conv(norm, dyn, lw.attn_conv_base, 0, tokens, conv);
            dump_f("attn_conv_in-" + std::to_string(il), conv, (size_t) tokens * H, true);
            if (precise) {
                q4_linear(lw.wq, q_dim, H, conv, tokens, q);
                q4_linear(lw.wk, kv_dim, H, conv, tokens, k);
                q4_linear(lw.wv, kv_dim, H, conv, tokens, v);
            } else {
                prepare(conv, tokens, H);
                q4_linear_prepared(lw.wq, q_dim + 2 * kv_dim, H, tokens, qkv);
                muse::split_qkv_f32(qkv, tokens, q_dim, kv_dim, q, k, v);
            }
            muse::rms_norm_heads_f32(q, lw.q_norm, tokens, n_head, head_dim, eps, q);
            muse::rms_norm_heads_f32(k, lw.k_norm, tokens, n_kv, head_dim, eps, k);
            muse::rope_neox_f32(q, tokens, n_head, head_dim, head_dim, pos0, freq_base);
            muse::rope_neox_f32(k, tokens, n_kv, head_dim, head_dim, pos0, freq_base);
            dump_f("Qcur-" + std::to_string(il), q, (size_t) tokens * q_dim, true);
            dump_f("Kcur-" + std::to_string(il), k, (size_t) tokens * kv_dim, true);
            dump_f("Vcur-" + std::to_string(il), v, (size_t) tokens * kv_dim, true);
            muse::kv_cache_store(views[il], k, v, tokens, pos0);
            muse::attention_prefill_noncausal(q, views[il], attn_out, tokens, n_head, pos0, window,
                                              1.f / std::sqrt((float) head_dim));
            q4_linear(lw.wo, H, q_dim, attn_out, tokens, cur);
            run_conv(cur, dyn, lw.attn_conv_base, 1, tokens, conv);
            muse::add_f32(x_in, conv, (int64_t) tokens * H, ffn_inp);
            dump_f("ffn_inp-" + std::to_string(il), ffn_inp, (size_t) tokens * H, true);
            muse::rms_norm_f32(ffn_inp, lw.ffn_norm, tokens, H, eps, norm2);
            dump_f("ffn_norm-" + std::to_string(il), norm2, (size_t) tokens * H, true);
            gemm_f32_wt(lw.ffn_conv_proj, 1664, H, norm2, tokens, dyn);
            run_conv(norm2, dyn, lw.ffn_conv_base, 0, tokens, conv);
            if (precise) {
                q4_linear(lw.gate, FFN, H, conv, tokens, gate);
                q4_linear(lw.up, FFN, H, conv, tokens, up);
                muse::swiglu_f32(gate, up, (int64_t) tokens * FFN, glu);
            } else {
                prepare(conv, tokens, H);
                q4_linear_prepared(lw.gate, 2 * FFN, H, tokens, gu);
                muse::swiglu_split_f32(gu, tokens, FFN, glu);
            }
            q4_linear(lw.down, H, FFN, glu, tokens, ffn_out);
            run_conv(ffn_out, dyn, lw.ffn_conv_base, 1, tokens, conv);
            muse::add_f32(ffn_inp, conv, (int64_t) tokens * H, x_out);
            dump_f("l_out-" + std::to_string(il), x_out, (size_t) tokens * H, true);
            std::swap(x_in, x_out);
            if (prof) {
                ck(cudaDeviceSynchronize(), "draft prof layer");
                const auto tl1 = std::chrono::steady_clock::now();
                std::cerr << "fwd layer " << il << " ms="
                          << std::chrono::duration<double, std::milli>(tl1 - tl0).count() << "\n";
            }
        }
        const auto tfl0 = std::chrono::steady_clock::now();
        muse::rms_norm_f32(x_in, out_norm, tokens, H, eps, norm);
        dump_f("result_norm", norm, (size_t) tokens * H, true);
        ck(cudaMemcpy(norm_host.data(), norm, (size_t) tokens * H * sizeof(float),
                      cudaMemcpyDeviceToHost), "draft norm D2H");
        gemm_f32_wt(selector_hidden, selector_rank, H, norm, tokens, sel_gate);
        ck(cudaMemcpy(gate_host.data(), sel_gate, (size_t) tokens * selector_rank * sizeof(float),
                      cudaMemcpyDeviceToHost), "draft gate D2H");
        ck(cudaDeviceSynchronize(), "draft forward sync");
        if (prof) {
            const auto tend = std::chrono::steady_clock::now();
            auto dms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            std::cerr << "fwd profile embed=" << dms(tf0, tf1) << " tail=" << dms(tfl0, tend) << "\n";
        }
    }

    void topk_row(const float * row, int k, std::vector<int> & ids, std::vector<float> & vals) {
        TopItem top[16];
        int n = 0;
        int mini = 0;
        for (int i = 0; i < vocab; ++i) {
            const float v = row[i];
            if (n < k) {
                top[n++] = {v, i};
                if (n == k) {
                    mini = 0;
                    for (int j = 1; j < k; ++j) {
                        if (top[j].v < top[mini].v || (top[j].v == top[mini].v && top[j].id > top[mini].id)) mini = j;
                    }
                }
            } else if (v > top[mini].v || (v == top[mini].v && i < top[mini].id)) {
                top[mini] = {v, i};
                mini = 0;
                for (int j = 1; j < k; ++j) {
                    if (top[j].v < top[mini].v || (top[j].v == top[mini].v && top[j].id > top[mini].id)) mini = j;
                }
            }
        }
        std::sort(top, top + k, [](const TopItem & a, const TopItem & b) {
            if (a.v != b.v) return a.v > b.v;
            return a.id < b.id;
        });
        ids.resize(k);
        vals.resize(k);
        for (int i = 0; i < k; ++i) { ids[i] = top[i].id; vals[i] = top[i].v; }
    }

    float selector_score(int cand_token, int pred_token, int pos) {
        const uint16_t * next = (const uint16_t *) selector_next + (size_t) cand_token * selector_rank;
        const uint16_t * prev = (const uint16_t *) selector_prev + (size_t) pred_token * selector_rank;
        const float * g = gate_host.data() + (size_t) pos * selector_rank;
        float sum = 0.f;
        for (int r = 0; r < selector_rank; ++r) {
            const float cond = bf16_to_f32(prev[r]) * g[r];
            sum += cond * bf16_to_f32(next[r]);
        }
        return sum;
    }
};

DFlashDraft::DFlashDraft(const std::string & model_path, MuseEngine & target, int max_ctx, int max_chunk)
    : impl_(new Impl(model_path, target, max_ctx, max_chunk)) {}

DFlashDraft::~DFlashDraft() = default;

int DFlashDraft::block_size() const { return impl_->block_size; }

size_t DFlashDraft::kv_state_bytes() const { return impl_->state_bytes(); }

int DFlashDraft::kv_capacity() const { return impl_->state_capacity(); }

size_t DFlashDraft::kv_rows_bytes(int rows) const { return impl_->rows_bytes(rows); }

void DFlashDraft::save_kv_state(uint8_t * host) const { impl_->save_state(host); }

void DFlashDraft::restore_kv_state(const uint8_t * host) { impl_->restore_state(host); }

void DFlashDraft::save_kv_rows(uint8_t * host, int slot_start, int rows) const {
    impl_->save_rows(host, slot_start, rows);
}

void DFlashDraft::restore_kv_rows(const uint8_t * host, int slot_start, int rows) {
    impl_->restore_rows(host, slot_start, rows);
}

void DFlashDraft::begin_save_kv_rows_async(uint8_t * host, int slot_start, int rows) {
    impl_->begin_save_rows_async(host, slot_start, rows);
}

void DFlashDraft::wait_kv_saves() { impl_->wait_kv_saves(); }

bool DFlashDraft::init_kv_cache(int slots) { return impl_->init_kv_cache(slots); }

void DFlashDraft::save_kv_cache(int slot) const { impl_->save_kv_cache(slot); }

void DFlashDraft::restore_kv_cache(int slot) { impl_->restore_kv_cache(slot); }

void DFlashDraft::restore_kv_blocks(const uint8_t * const * hosts, const int * starts,
                                    const int * rows, int nblocks) {
    impl_->restore_blocks(hosts, starts, rows, nblocks);
}

void DFlashDraft::inject(const float * features_host, int n_tokens, int start_pos) {
    if (n_tokens <= 0) return;
    const int ncap = impl_->target->capture_layers_count();
    if (ncap != 5) throw std::runtime_error("draft: target must capture 5 layers");
    if (std::getenv("MUSE_SPEC_DEBUG")) {
        double mn = 1e30, mx = -1e30, sum = 0.0; long long cnt = 0; int bad = 0;
        for (size_t z = 0; z < (size_t) n_tokens * ncap * impl_->H; ++z) {
            const float v = features_host[z];
            if (!std::isfinite(v)) ++bad;
            mn = std::min(mn, (double) v); mx = std::max(mx, (double) v); sum += v; ++cnt;
        }
        std::cerr << "inject n=" << n_tokens << " pos=" << start_pos << " feat_min=" << mn
                  << " feat_max=" << mx << " feat_mean=" << (sum / cnt) << " bad=" << bad << "\n";
        for (int s = 0; s < ncap; ++s) {
            double smn = 1e30, smx = -1e30, ssum = 0.0;
            for (int t = 0; t < n_tokens; ++t) {
                const float * fp = features_host + ((size_t) t * ncap + s) * impl_->H;
                for (int z = 0; z < impl_->H; ++z) {
                    smn = std::min(smn, (double) fp[z]);
                    smx = std::max(smx, (double) fp[z]);
                    ssum += fp[z];
                }
            }
            const size_t fi = (size_t) s * impl_->H;
            std::cerr << "  slot " << s << " min=" << smn << " max=" << smx
                      << " mean=" << (ssum / ((double) n_tokens * impl_->H))
                      << " first=" << features_host[fi] << "," << features_host[fi+1] << "\n";
        }
    }
    int off = 0;
    while (off < n_tokens) {
        const int rows = std::min(impl_->draft_chunk, n_tokens - off);
        impl_->inject_chunk(features_host + (size_t) off * ncap * impl_->H, rows, start_pos + off);
        off += rows;
    }
}

void DFlashDraft::draft_greedy(int anchor_id, int pos0, int n_max, std::vector<int> & out) {
    out.clear();
    if (n_max <= 0) return;
    n_max = std::min(n_max, impl_->block_size - 1);
    const int tokens = n_max + 1;
    std::vector<int> ids(tokens, impl_->mask_token);
    ids[0] = anchor_id;
    const bool timing = std::getenv("MUSE_DRAFT_TIMING") != nullptr;
    const auto td0 = std::chrono::steady_clock::now();
    impl_->draft_forward(ids.data(), tokens, pos0);
    const auto td1 = std::chrono::steady_clock::now();
    const int K = impl_->selector_top_k;
    std::vector<int> cand_ids((size_t) tokens * K);
    std::vector<float> cand_vals((size_t) tokens * K);
    impl_->target->head_topk_from_host(impl_->norm_host.data(), tokens, K,
                                       cand_ids.data(), cand_vals.data());
    const auto td2 = std::chrono::steady_clock::now();
    cudaSetDevice(0);

    int pred_token = anchor_id;
    for (int i = 1; i <= n_max; ++i) {
        const int * cids = cand_ids.data() + (size_t) i * K;
        const float * cvals = cand_vals.data() + (size_t) i * K;
        float best = -INFINITY;
        int best_j = 0;
        for (int j = 0; j < K; ++j) {
            const float sc = cvals[j] + impl_->selector_score(cids[j], pred_token, i);
            if (sc > best) { best = sc; best_j = j; }
        }
        if (std::getenv("MUSE_SPEC_DEBUG") && (i == 1 || i == 2)) {
            std::cerr << "draft row " << i << " top4:";
            for (int j = 0; j < std::min(4, K); ++j) {
                std::cerr << " (" << cids[j] << "," << cvals[j] << ","
                          << impl_->selector_score(cids[j], pred_token, i) << ")";
            }
            std::cerr << " chosen=" << cids[best_j] << " score=" << best << "\n";
        }
        out.push_back(cids[best_j]);
        pred_token = cids[best_j];
    }
    if (timing) {
        const auto td3 = std::chrono::steady_clock::now();
        std::cerr << "draft_phase forward=" << std::chrono::duration<double, std::milli>(td1 - td0).count()
                  << " head=" << std::chrono::duration<double, std::milli>(td2 - td1).count()
                  << " selector=" << std::chrono::duration<double, std::milli>(td3 - td2).count() << "\n";
    }
}
