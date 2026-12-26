// Project Neo: Qwen4-35B-A3B (qwen4exp) on one P100. Weights, state and the forward pass.
#pragma once
#include "gguf.h"
#include "kvs.h"
#include "matvec.h"
#include "pages.h"
#include "sample.h"
#include "scratch.h"

#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <vector>

namespace solo {

struct HParams {
    int n_embd = 2048, hc = 4, hc_lr = 256, n_layer = 40, n_vocab = 248320;
    int n_head = 16, n_kv = 2, head_dim = 256, n_rot = 64;
    float rope_base = 1e7f, eps = 1e-6f;
    int n_expert = 256, n_used = 8, n_ff = 512, n_ff_sh = 512;
    int ssm_conv = 4, ssm_state = 128, ssm_kh = 16, ssm_vh = 32;  // GDN: 16 key heads, 32 value heads of 128
    int idx_heads = 4, idx_dim = 128, idx_topk = 2048, kpool = 4;
    // PLE n-gram embedding
    int ple_layer = 1, ple_ngram = 3, ple_heads_per = 8, ple_heads = 16, ple_kernel = 4, ple_dim = 128;
    int ple_eos = 248044, ple_image = 248056;
    uint64_t ple_mult[8] = {};
    uint32_t ple_off[64] = {}, ple_vocab[64] = {};
    std::vector<bool> recurrent;  // per layer
};

struct Layer {
    bool recr = false, ple = false;
    // hyper-connections
    const float *hc_attn_norm = nullptr, *hc_ffn_norm = nullptr;  // [4*2048]
    DW hc_attn_di, hc_attn_up, hc_ffn_di, hc_ffn_up;             // down|inject [8192 -> 260], up [256 -> 8192]
    const uint8_t *hc_attn_up_q6h = nullptr, *hc_ffn_up_q6h = nullptr;  // up in the hc_tail pair layout (Q6_K)
    // gated delta net
    DW qkvz, ba, ssm_out;
    const float *conv_w = nullptr, *dt = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
    // QSA
    DW wq, wk, wv, wo, idx_q, idx_k;
    const float *q_norm = nullptr, *k_norm = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    int attn_index = -1;  // 0..9 among the attention layers
    // PLE
    DW ple_key, ple_value;
    const float *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr, *ple_conv = nullptr;
    // MoE
    DW router, gate_e, up_e, down_e, gate_sh, up_sh, down_sh;
    const float* sh_gate = nullptr;  // [2048]
    // MTP block only
    DW eh_proj, mtp_head_down, mtp_head_up;
    const float *enorm = nullptr, *hnorm = nullptr, *mtp_head_norm = nullptr;
};

struct ModelOptions {
    int max_ctx = 65536;
    int max_batch = 512;      // tokens per forward call; 0: the largest of 2048, 1024, 512 that fits
    bool kv_int8 = true;      // q8_0 K/V with Hadamard rotation (as llama.cpp's q8_0 cache); else f16
    bool load_mtp = false;
    int logit_rows = 32;      // logits kept in VRAM at once (a draft window has up to 16)
    int kv_stream = -1;       // K/V streaming from system RAM (kvs.h): 1 on, 0 off, -1 when the K/V cache does not fit in VRAM
    int kv_window = 0;        // streaming: tokens of K/V per layer kept in VRAM with the context full; 0 = all that fit
    size_t reserve_extra = 0; // VRAM left untouched by reserve() for allocations made after the model (vision, snapshots)
    int slots = 1;            // concurrent sequence states sharing weights/scratch (1, or 2 with a VMM KV pool)
    int device = 0;
    // Layer split: trunk layers [layer_begin, layer_end) on this card. -1: through n_layer. The first stage embeds and the
    // last one runs the output head; in between the caller hands the residual over through pinned host memory.
    int layer_begin = 0;
    int layer_end = -1;
    // Several cards in one process share one store (pages.h), so that a parked conversation can move between them. Empty:
    // this model makes its own, which is what one card does. The sizes must match the model (checked on attach).
    std::shared_ptr<SlabStore> store;
};

class Model {
public:
    Model(const std::string& path, const ModelOptions& opt);
    ~Model();

    // Run T tokens at positions pos0..pos0+T-1 of the single sequence. Writes logits for the last token, or for all
    // T tokens if all_logits (host buffer, T*n_vocab floats).
    // deferred: draft verification, the recurrent state is not advanced until commit(n) (n <= T <= 8)
    void forward(const int* tokens, int T, int pos0, float* logits_host, bool all_logits, bool deferred = false,
                 bool no_lead_sync = false);
    // A later stage of a layer split: takes the residual rows (T * hc * n_embd floats, host) instead of tokens.
    void forward_res(const float* res_host, int T, int pos0, float* logits_host, bool all_logits,
                     bool deferred = false, bool no_sync = false);
    // The residual of the last forward call, on pinned host memory (T * hc * n_embd floats); the first stage's output.
    const float* stage_res() const;
    // Vision: decoder rows (n_tok * n_embd floats, host) take the place of the token embeddings of the
    // positions [pos0, pos0 + n_tok) in the forward calls that cover them (the prefill chunk that does).
    void set_image(int pos0, int n_tok, const float* rows);
    void clear_image();
    // copy the last head output (opt.logit_rows rows, the last call's logits) to host
    void last_logits(float* out);
    // SOLO_NGRAM=ssd: ask the disk for the n-gram rows of tokens [pos, pos + T) of a sequence (returns at once)
    void prefetch_rows(const int* seq, int pos, int T);
    void ngram_rows(const int* seq, int p, size_t* rows) const;  // the table rows of token p: hp.ple_heads of them
    void commit(int n);
    // trunk residual rows of the last forward call (T rows of hc*n_embd, device), the MTP input
    const float* h_rows_dev() const;
    // MTP block over T tokens (see model.cu); logits_host (n_vocab floats, last token) may be null
    void mtp_forward(const int* tokens, int T, int pos0, const float* h_dev, float* logits_host, bool kv_only = false);
    const float* mtp_out_dev() const;
    void mtp_catchup(const int* toks, int n, int pos0);
    void mtp_draft(int tok, int pos, int step);
    void mtp_reset();
    void set_draft_head(int on);          // use the quantized draft head when present
    bool draft_head_is_q5() const;        // the draft head is a Q5L copy
    // sample rows of the last call's logits on the GPU (tok: ids; top_p: top probability at temperature 1)
    // pen (optional): loop guard penalties per row, applied to the logits before sampling (trunk logits only)
    void sample(int rows, const SampleParams& sp, uint64_t seed, int* tok, float* top_p, const RowPen* pen = nullptr);
    void reset();  // clear the active slot's sequence state
    void select_slot(int slot);  // switch the active sequence state/KV pool slot (slots > 1)
    void release_kv_slot(int slot);  // multi-slot: return one sequence's VMM K/V pages to the shared pool
    void ensure_kv(int slot, size_t length);  // map VMM pages needed by a sequence length
    void trim_kv(int slot, size_t length);     // unmap pages beyond the live/snapshot coverage
    void* vmm_stage_map(int idx, size_t bytes); // optional staging from the VMM pool (multi-slot snapshots)
    void vmm_stage_release(int idx);
    // PLE n-gram rows depend on the recent tokens; restore the host history when a snapshot is loaded.
    void set_history(const int* tokens, int n);
    // Snapshot of everything that cannot be rolled back to an earlier token: GDN and PLE state, the indexer's open block, the MTP
    // input row, and the last logits. K/V rows and index keys below the position stay in place. save_state returns at once
    // (the copy is ordered before any later work); both need state_bytes() of pinned memory
    size_t state_bytes() const;
    void save_state(uint8_t* host);
    void load_state(const uint8_t* host);
    void load_state_async(const uint8_t* host);  // H2D copies on the model stream, no sync
    void sync_state_stream();                   // wait for load_state_async / other stream work
    // Snapshot to host without blocking the model stream: D2D into dev staging, then D2H on copy_st.
    void save_state_async_host(uint8_t* host, uint8_t* staging, cudaStream_t copy_st, cudaEvent_t ready,
                               cudaEvent_t done);
    void wait_copy_done(cudaEvent_t done);      // order the model stream after a previous host copy
    // same snapshot to/from device memory (D2D): rollback of a speculative forward on a stage
    void save_state_dev(uint8_t* dev);
    void load_state_dev(const uint8_t* dev);
    void rollback(int pos);  // K/V streaming: the sequence goes on from token pos, earlier than its end
    // Conversations (K/V streaming only). The running sequence owns pages of the store (pages.h). park_seq writes out what is only in
    // VRAM and hands the pages over: the first `pos` tokens of the sequence are then complete in them. resume_seq goes on from token
    // pos of a sequence parked in `pages` with its tokens; load_state() is separate. The caller keeps its references; taken: it
    // gives them up right after, so a partly filled page need not be copied for it
    bool can_park() const;
    std::vector<int> park_seq(int pos);
    void resume_seq(const std::vector<int>& pages, int pos, const int* tokens, bool taken);
    size_t kv_host_bytes() const;  // system memory the older K/V of a full context takes (0: no streaming)
    size_t page_count() const;  // pages the running sequence holds
    bool kv_streaming() const;
    size_t kv_token_bytes() const;  // K+V bytes of one token across this stage's attention layers
    void kv_save_rows(int pos0, int n, void* host);       // copy K/V rows [pos0, pos0+n) for prompt snapshots
    void kv_load_rows(int pos0, int n, const void* host);
    // pooled indexer keys of one 4-token block across the stage's attention layers (including the MTP block)
    size_t idx_block_bytes() const;
    void idx_save_blocks(int b0, int b1, void* host);
    void idx_load_blocks(int b0, int b1, const void* host);
    // The store this model uses. With ModelOptions::store it is the shared one; the sizes are checked here, so that a
    // model never hands pages to a store that would hand them to another model of a different size.
    std::shared_ptr<SlabStore> store;
    // run every kernel path once at full size (the driver sizes its own buffers then), seal the GPU memory (mem.h)
    void warm_up();
    struct KvStats { int window, ring; size_t host_bytes; long long fetched, unslotted, hits, staged; };
    KvStats kv_stats();  // window 0: streaming is off; block counts since the last reset
    size_t vram_free_ready = 0;  // free VRAM after warm_up()

    HParams hp;
    ModelOptions opt;
    std::unique_ptr<GGUF> gguf;
    // The GPU scratch of this model (gemm, matvec, hc). Several cards in one process each have their own; the calling
    // thread points at the one it serves (scratch.h). Made before the first allocation, freed with the model.
    Scratch scratch;
    // Make this model's scratch and card current for the calling thread. Every request does this first.
    void activate();
    // The sizes of the conversation store's slabs for a model file, without loading it (the pool makes one store for all
    // cards before the first one loads). Throws if the file is not a qwen4exp model.
    struct StoreSizes {
        size_t page = 0, snap = 0;  // one 4,096-token page, one state snapshot
        int n_attn = 0;             // attention layers (the rest are recurrent)
    };
    static StoreSizes store_sizes(const std::string& path, bool mtp);
    std::vector<Layer> layers;  // n_layer (+1 for MTP)
    int stage_begin = 0, stage_end = 0;  // trunk layer range on this card
    bool stage_first = true, stage_last = true;
    DW output, head_down, head_up;
    const float* head_norm = nullptr;
    const GTensor* tok_embd = nullptr;  // BF16, host (mmap)
    const GTensor* ple_table = nullptr; // BF16, host (mmap)
    size_t vram_weights = 0;

    struct Impl;
    std::unique_ptr<Impl> im;

private:
    size_t alloc_buffers(int n_attn, int n_recr, int ctx, int batch, size_t pool, bool dry);
    KVView kv_base(int ai);
    void need_pages(int n);
    int own_page(int id);
    void write_out(int ai, int end);
    KVView kv_view(int ai, int T, int pos0);
    void kv_attend(const KVView& kv, int ai, int T, int pos0, const int* dpos, const float* gate_qf = nullptr);
    void reserve(size_t weights, int n_attn, int n_recr);
    void body(int T, int pos0, bool sparse, bool all_logits, bool graph, bool deferred);
    void mtp_body(int T, int pos0, bool sparse, bool logits, bool graph, bool kv_only = false);
    void head(const float* res, const float* norm, const DW& down, const DW& up, int n, int nv = 0);
    void attn_layer(const Layer& L, int T, int pos0, bool sparse, bool graph, const int* dpos = nullptr, bool kv_only = false);
    void ffn_layer(const Layer& L, int T);
};

}  // namespace solo
