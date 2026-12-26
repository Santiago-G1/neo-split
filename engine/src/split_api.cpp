// Project Neo: C API for the two-card layer split (solo_split_server). One context, one sequence, two Models.
// No MTP, no drafting, no parking: those stay in the single-card Generator.
#include "model.h"
#include "sample.h"
#include "vision.h"
#include "util.h"

#include <algorithm>
#include <atomic>
#include <unordered_map>
#include <condition_variable>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <memory>
#include <vector>

using namespace solo;

static inline uint64_t h3(int a, int b, int c) {
    uint64_t x = (uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ull;
    x ^= (uint64_t)(uint32_t)b * 0xC2B2AE3D27D4EB4Full + (x << 7);
    x ^= (uint64_t)(uint32_t)c * 0x165667B19E3779F9ull + (x >> 5);
    return x;
}

struct Hash128 { uint64_t a, b; };
static const uint64_t HASH_A0 = 0x6a09e667f3bcc909ull, HASH_B0 = 0xbb67ae8584caa73bull;

static inline uint64_t hash_mix(uint64_t z) {
    z ^= z >> 30;
    z *= 0xbf58476d1ce4e5b9ull;
    z ^= z >> 27;
    z *= 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static inline void hash_event(Hash128& h, uint64_t tag, uint64_t v) {
    h.a = hash_mix(h.a ^ (v + tag * 0x9E3779B97F4A7C15ull));
    h.b = hash_mix(h.b ^ (v + tag * 0xC2B2AE3D27D4EB4Full));
}

struct SplitImg { size_t pos, n; };
static constexpr int kHotB = 8;  // hot B-state snapshots per worker, mapped from free VMM pool pages
static constexpr int kHotA = 8;  // hot A-state snapshots per worker

// Content-addressed host copies of the A/B recurrent state. A buffer is allocated only when a hot GPU
// stage must be materialized, and every live worker slot with the same prefix hash shares one buffer.
struct SnapBuf {
    uint8_t* data = nullptr;
    size_t bytes = 0;
    bool host_ok = true;
};
struct SnapKey {
    uint64_t a, b;
    uint8_t stage;
    bool operator==(const SnapKey& o) const { return a == o.a && b == o.b && stage == o.stage; }
};
struct SnapKeyHash {
    size_t operator()(const SnapKey& k) const {
        uint64_t x = k.a ^ (k.b + 0x9E3779B97F4A7C15ull + (k.a << 6) + (k.a >> 2));
        return (size_t)(x ^ ((uint64_t)k.stage * 0xC2B2AE3D27D4EB4Full));
    }
};
struct SnapStats {
    std::atomic<unsigned long long> saves{0}, save_hits{0}, save_misses{0}, hash_dups{0};
    std::atomic<unsigned long long> materialize{0}, materialize_merges{0};
    std::atomic<unsigned long long> allocs{0}, alloc_fails{0}, frees{0};
    std::atomic<unsigned long long> bytes_live{0}, bytes_alloc_total{0}, bytes_free_total{0};
    std::atomic<unsigned long long> live{0};  // live shared state identities (host-backed or hot-only)
};

struct SplitCtx;
struct SplitShared {
    std::unique_ptr<Model> a, b;
    std::mutex mu;
    std::shared_ptr<Vision> vis;
    int slots = 1;
    SplitCtx* handles[2] = {nullptr, nullptr};
    std::unordered_map<SnapKey, std::weak_ptr<SnapBuf>, SnapKeyHash> snap_pool;
    SnapStats snap_stats;
    // GPU1 state is slow to restore over PCIe Gen2 x4; each slot keeps a small LRU of B snapshot states in free VMM pages.
    uint8_t* b_stage[2][kHotB] = {};
    cudaStream_t b_copy[2] = {nullptr, nullptr};
    cudaEvent_t b_ready[2] = {nullptr, nullptr}, b_done[2] = {nullptr, nullptr};
    bool b_used[2] = {false, false};
    int b_hot_slot[2][kHotB] = {{-1,-1,-1,-1,-1,-1,-1,-1}, {-1,-1,-1,-1,-1,-1,-1,-1}};
    uint8_t* a_stage[2][kHotA] = {};
    cudaStream_t a_copy[2] = {nullptr, nullptr};
    cudaEvent_t a_ready[2] = {nullptr, nullptr}, a_done[2] = {nullptr, nullptr};
    bool a_used[2] = {false, false};
    int a_hot_slot[2][kHotA] = {{-1,-1,-1,-1,-1,-1,-1,-1}, {-1,-1,-1,-1,-1,-1,-1,-1}};
};

struct KVChunk { int pos; std::shared_ptr<std::vector<uint8_t>> buf; size_t off = 0, len = 0; };
struct PKChunk { int b; std::shared_ptr<std::vector<uint8_t>> buf; size_t off = 0, len = 0; };
struct SnapKV {
    std::vector<uint8_t> valid;  // one bit per context position: row still valid in the device K/V cache
    std::vector<KVChunk> chunks; // host copies of rows overwritten since the snapshot was saved
    std::vector<uint8_t> valid_pk;  // one bit per complete 4-token block whose pooled indexer key is still valid
    std::vector<PKChunk> pk_chunks; // host copies of complete indexer-key blocks overwritten since the snapshot
    size_t bytes = 0;
    void drop() { valid.clear(); chunks.clear(); valid_pk.clear(); pk_chunks.clear(); bytes = 0; }
};

static inline bool kv_bit(const std::vector<uint8_t>& v, size_t p) {
    return (p >> 3) < v.size() && ((v[p >> 3] >> (p & 7)) & 1) != 0;
}
static inline void kv_set_bit(std::vector<uint8_t>& v, size_t p, bool on) {
    if ((p >> 3) >= v.size()) return;
    uint8_t& b = v[p >> 3];
    if (on) b |= (uint8_t)(1u << (p & 7)); else b &= (uint8_t)~(1u << (p & 7));
}

// One token of the chained 128-bit prompt hash: image spans carry a block header and the request salt.
static inline void hash_token(Hash128& h, size_t p, int tok, const std::vector<SplitImg>& spans,
                              bool salt_valid, uint64_t salt_hi, uint64_t salt_lo) {
    bool in = false;
    if (!spans.empty()) {
        for (const auto& s : spans)
            if (p == s.pos) {
                hash_event(h, 3, s.n);
                if (salt_valid) { hash_event(h, 4, salt_hi); hash_event(h, 5, salt_lo); }
                else hash_event(h, 6, 0);
            }
        for (const auto& s : spans)
            if (p >= s.pos && p < s.pos + s.n) { in = true; break; }
    }
    hash_event(h, in ? 2 : 1, (uint32_t)tok);
}

struct SplitCtx {
    std::shared_ptr<SplitShared> sh;
    Model* a = nullptr;
    Model* b = nullptr;
    int slot = 0;
    // Lookup drafting (the same proposal the single-card Generator makes): find an earlier occurrence of the
    // last 3 tokens in seq, propose what followed it, verify last + the drafts in one batched forward, and
    // commit only the accepted prefix. Off unless solo_split_draft(1).
    bool draft = false;
    int lookup_max = 15, lookup_min = 2;
    // Cross-card speculation (SOLO_SPLIT_PIPE=1): while B runs token i on card 1, A computes the residual of
    // a guessed token i+1 on card 0; a wrong guess rolls A back from a device-side snapshot (D2D).
    bool pipe = false;
    uint8_t* astate = nullptr;
    float* rbuf = nullptr;  // pinned copy of A's residual for the token being processed
    bool a_spec = false;
    int a_spec_tok = -1;
    // Deeper pipeline (SOLO_SPLIT_PIPE_DEPTH=2): B verifies a 1-or-2-token chain (last + optional draft) while
    // A prepares the next chain. The chain length adapts to the measured per-token acceptance (p2_acc).
    bool pipe2 = false;
    int p2_depth = 5;
    double p2_min = 0.85;
    double p2_min3 = 0.93;
    double p2_min4 = 0.96;
    double p2_min5 = 0.97;
    double p2_min6 = 0.98;
    double p2_min7 = 0.985;
    double p2_min8 = 0.99;
    int chain_n = 0;
    int chain_tok[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    uint8_t* astate2 = nullptr;
    uint8_t* p2_before = nullptr;  // state at the committed position (astate or astate2)
    double p2_acc = 0.5;
    long long p2_steps = 0, p2_draft = 0, p2_accept = 0;
    // Prompt-boundary state snapshots of both stages. Content-addressed by a chained 128-bit hash of the
    // prefix (tokens, image spans and request salt); positional fallback stays available with SOLO_SNAP_HASH=0.
    int snap_n = 0;
    // Slots [0, snap_period_n) hold periodic snapshots; [snap_period_n, snap_n) hold end-of-prompt snapshots.
    // Keeping the two rings separate stops a long prefill's periodic copies from evicting other sessions' end state.
    int snap_period_n = 0, snap_next_period = 0, snap_next_end = 0;
    bool snap_hash = true;
    bool snap_debug = false;
    bool snap_dedup = false;        // share identical A/B state copies between slots
    bool snap_dedup_debug = false;
    size_t snap_max = 0;  // upper bound of published snapshot positions (early-out for kv_before_write)
    std::vector<size_t> snap_pos;
    std::vector<uint8_t*> snap_a, snap_b;
    std::vector<uint8_t> snap_a_host_ok, snap_b_host_ok;  // host copy current (lazy when a hot stage exists)
    std::vector<std::shared_ptr<SnapBuf>> snap_buf_a, snap_buf_b;  // direct/multi-slot: lazily allocated host states
    bool snap_host = false;  // snapshot state in pinned host RAM instead of VRAM
    bool snap_direct = false;  // multi-slot: host state without GPU staging, synchronous restore
    uint8_t* snap_host_a = nullptr;
    uint8_t* snap_host_b = nullptr;
    uint8_t* snap_stage_a = nullptr;  // one GPU staging slot per stage for async host copies
    uint8_t* snap_stage_b = nullptr;
    cudaStream_t snap_copy_a = nullptr, snap_copy_b = nullptr;
    cudaEvent_t snap_ready_a = nullptr, snap_ready_b = nullptr;
    cudaEvent_t snap_done_a = nullptr, snap_done_b = nullptr;
    bool snap_copy_used_a = false, snap_copy_used_b = false;
    int snap_stage_slot_a = -1, snap_stage_slot_b = -1;  // last slot resident in the GPU staging buffer
    bool snap_stage_valid_a = false, snap_stage_valid_b = false;
    std::vector<Hash128> snap_h;
    std::vector<uint8_t> snap_img;
    std::vector<uint8_t> snap_periodic;
    std::vector<uint8_t> snap_bad;  // direct path: state could not be backed after a host alloc failure
    std::vector<uint64_t> snap_ts;
    uint64_t snap_clock = 0;
    Hash128 seq_h;
    std::vector<SplitImg> img_spans;
    uint64_t salt_hi = 0, salt_lo = 0;
    bool salt_valid = false;
    // K/V rows of prompt snapshots: only rows overwritten after the snapshot are copied to host RAM.
    bool snap_kv = false;
    size_t kv_bits = 0, kv_token_a = 0, kv_token_b = 0, kv_budget = 0;
    std::vector<SnapKV> kv_a, kv_b;
    std::unique_ptr<std::atomic<uint8_t>[]> kv_ok;
    bool snap_time = false;
    double snap_before_s = 0, snap_restore_s = 0, snap_save_s = 0;
    unsigned long long snap_before_calls = 0, snap_restore_calls = 0, snap_save_calls = 0, snap_rows = 0;
    long long snap_requests = 0, snap_seq_hits = 0, snap_snapshot_hits = 0, snap_periodic_hits = 0;
    long long snap_misses = 0, snap_evictions = 0, snap_periodic_evictions = 0, snap_end_evictions = 0;
    long long snap_reused_tokens = 0;
    long long spec_try = 0, spec_hit = 0;
    // MTP drafting: the last stage carries the MTP block (SOLO_SPLIT_MTP=1); the draft chain uses its
    // logits exactly like the single-card Generator does.
    bool mtp = false;
    int mtp_max = 3;
    float mtp_gate = 0.7f;
    double macc_s = 6, macc_t = 10;
    // Per-request MTP acceptance for choosing the Q5L draft head; reset on every prompt.
    double q5_s = 6, q5_t = 10;
    std::unordered_map<uint64_t, std::vector<int>> idx3;
    int indexed = 0;
    long long n_steps = 0, n_drafted = 0, n_accepted = 0, n_emitted = 0;
    // the single-card Generator's draft sizing: expected tokens / measured window cost
    double acc_s = 5, acc_t = 10;
    double cost[17] = {0, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125, 135, 145, 155, 165, 175};
    int best_len(int avail, double a) const {
        int best = 0;
        double best_v = 1.0 / cost[1];
        double e = 1.0, ak = 1.0;
        for (int k = 1; k <= avail && k + 1 <= 16; ++k) {
            ak *= a;
            e += ak;
            const double v = e / cost[k + 1];
            if (v > best_v) { best_v = v; best = k; }
        }
        return best;
    }
    int lookup_draft(int ctx_last, int maxlen, std::vector<int>& d) {
        d.clear();
        const int n = (int)seq.size();
        if (n < 3 || maxlen <= 0) return 0;
        for (int i = std::max(indexed, 2); i < n; ++i) idx3[h3(seq[i - 2], seq[i - 1], seq[i])].push_back(i);
        indexed = std::max(indexed, n);
        auto tok = [&](int i) { return i == n ? ctx_last : seq[i]; };
        auto it = idx3.find(h3(tok(n - 2), tok(n - 1), tok(n)));
        if (it == idx3.end()) return 0;
        int best = -1, best_m = 0;
        const auto& v = it->second;
        for (int k = (int)v.size() - 1, tried = 0; k >= 0 && tried < 32; --k, ++tried) {
            const int e = v[k];
            if (e >= n) continue;
            int m = 0;
            while (m < 64 && e - m >= 0 && n - m >= 0 && seq[e - m] == tok(n - m)) ++m;
            if (m > best_m) { best_m = m; best = e; }
        }
        if (best < 0 || best_m < std::max(3, lookup_min)) return 0;
        const int len = std::min({maxlen, n - 1 - best, 2 * best_m});
        for (int i = 1; i <= len; ++i) d.push_back(seq[best + i]);
        return (int)d.size();
    }
    // Same lookup with up to two virtual suffix tokens that are not in seq yet (the speculative chain).
    // Only committed seq positions are indexed as occurrences; the suffix is context only.
    int lookup_draft_v(const int* extra, int extra_n, int maxlen, std::vector<int>& d) {
        d.clear();
        const int n = (int)seq.size();
        if (maxlen <= 0 || n + extra_n < 3) return 0;
        for (int i = std::max(indexed, 2); i < n; ++i) idx3[h3(seq[i - 2], seq[i - 1], seq[i])].push_back(i);
        indexed = std::max(indexed, n);
        auto tok = [&](int i) -> int { return i < n ? seq[i] : extra[i - n]; };
        const int nv = n + extra_n;
        auto it = idx3.find(h3(tok(nv - 3), tok(nv - 2), tok(nv - 1)));
        if (it != idx3.end()) {
            static const int freq = env_int("SOLO_SPLIT_DRAFT_FREQ", 1);
            int best = -1, best_m = 0;
            int cand_e[32], cand_m[32], nc = 0;
            const auto& v = it->second;
            for (int k = (int)v.size() - 1, tried = 0; k >= 0 && tried < 32; --k, ++tried) {
                const int e = v[k];
                if (e >= n) continue;
                int m = 0;
                while (m < 64 && e - m >= 0 && nv - 1 - m >= 0 && seq[e - m] == tok(nv - 1 - m)) ++m;
                if (m > best_m) best_m = m;
                cand_e[nc] = e;
                cand_m[nc] = m;
                ++nc;
            }
            if (best_m >= std::max(3, lookup_min)) {
                for (int i = 0; i < nc; ++i)
                    if (cand_m[i] == best_m) { best = cand_e[i]; break; }  // most recent at the maximum match
                if (freq && nc > 1) {
                    int tokv[32], cnt[32], nt = 0;
                    for (int i = 0; i < nc; ++i) {
                        if (cand_m[i] != best_m || cand_e[i] + 1 >= n) continue;
                        const int f = seq[cand_e[i] + 1];
                        int j = 0;
                        while (j < nt && tokv[j] != f) ++j;
                        if (j == nt) { tokv[nt] = f; cnt[nt] = 1; ++nt; }
                        else ++cnt[j];
                    }
                    if (nt > 0) {
                        int bi = 0;
                        for (int j = 1; j < nt; ++j) if (cnt[j] > cnt[bi]) bi = j;
                        if (cnt[bi] > 1) {
                            for (int i = 0; i < nc; ++i)
                                if (cand_m[i] == best_m && cand_e[i] + 1 < n &&
                                    seq[cand_e[i] + 1] == tokv[bi]) { best = cand_e[i]; break; }
                        }
                    }
                }
            }
            if (best >= 0) {
                const int len = std::min({maxlen, n - 1 - best, 2 * best_m});
                for (int i = 1; i <= len; ++i) d.push_back(seq[best + i]);
                if (!d.empty()) return (int)d.size();
            }
        }
        const int t1 = tok(nv - 1);
        const int t0 = nv >= 2 ? tok(nv - 2) : -1;
        for (int i = n - 1; i >= 1 && i >= n - 8192; --i)
            if (seq[i - 1] == t0 && seq[i] == t1 && i + 1 < n) {
                const int len = std::min(maxlen, n - (i + 1));
                for (int k = 1; k <= len; ++k) d.push_back(seq[i + k]);
                if (!d.empty()) return (int)d.size();
            }
        for (int i = n - 2; i >= 0 && i >= n - 8192; --i)
            if (seq[i] == t1 && i + 1 < n) {
                const int len = std::min(maxlen, n - (i + 1));
                for (int k = 1; k <= len; ++k) d.push_back(seq[i + k]);
                if (!d.empty()) return (int)d.size();
            }
        return 0;
    }
    std::vector<int> stop;
    SampleParams sp;
    uint64_t seed = 0;
    int pos = 0, last = -1;
    std::vector<int> seq;  // every token the two stages have processed, for append-only prefix reuse
    long budget = -1;
    bool stopped = false;
    std::atomic<bool> cancel{false};  // set from the server thread when the client leaves
    float* pbuf[2] = {nullptr, nullptr};  // pinned residual, two chunks in flight
    int hc = 0, batch = 0;
};

static inline void select_ctx_slot(SplitCtx* c) {
    if (c->sh->slots > 1) {
        c->a->select_slot(c->slot);
        c->b->select_slot(c->slot);
    }
}
struct SharedGuard {
    std::unique_lock<std::mutex> lk;
    SplitCtx* c;
    explicit SharedGuard(SplitCtx* ctx) : lk(ctx->sh->mu), c(ctx) { select_ctx_slot(c); }
};

static void pipe_setup(SplitCtx* c) {
    if (!c->pipe) return;
    const char* pd = getenv("SOLO_SPLIT_PIPE_DEPTH");
    c->p2_depth = pd ? atoi(pd) : 5;
    if (c->p2_depth < 1) c->p2_depth = 1;
    if (c->p2_depth > 8) c->p2_depth = 8;
    const char* pm = getenv("SOLO_SPLIT_PIPE2_MIN");
    c->p2_min = pm ? atof(pm) : 0.85;
    if (c->p2_min < 0.0) c->p2_min = 0.0;
    if (c->p2_min > 1.0) c->p2_min = 1.0;
    const char* pm3 = getenv("SOLO_SPLIT_PIPE3_MIN");
    c->p2_min3 = pm3 ? atof(pm3) : 0.93;
    if (c->p2_min3 < 0.0) c->p2_min3 = 0.0;
    if (c->p2_min3 > 1.0) c->p2_min3 = 1.0;
    const char* pm4 = getenv("SOLO_SPLIT_PIPE4_MIN");
    c->p2_min4 = pm4 ? atof(pm4) : 0.96;
    if (c->p2_min4 < 0.0) c->p2_min4 = 0.0;
    if (c->p2_min4 > 1.0) c->p2_min4 = 1.0;
    const char* pm5 = getenv("SOLO_SPLIT_PIPE5_MIN");
    c->p2_min5 = pm5 ? atof(pm5) : 0.97;
    if (c->p2_min5 < 0.0) c->p2_min5 = 0.0;
    if (c->p2_min5 > 1.0) c->p2_min5 = 1.0;
    const char* pm6 = getenv("SOLO_SPLIT_PIPE6_MIN");
    c->p2_min6 = pm6 ? atof(pm6) : 0.98;
    if (c->p2_min6 < 0.0) c->p2_min6 = 0.0;
    if (c->p2_min6 > 1.0) c->p2_min6 = 1.0;
    const char* pm7 = getenv("SOLO_SPLIT_PIPE7_MIN");
    c->p2_min7 = pm7 ? atof(pm7) : 0.985;
    if (c->p2_min7 < 0.0) c->p2_min7 = 0.0;
    if (c->p2_min7 > 1.0) c->p2_min7 = 1.0;
    const char* pm8 = getenv("SOLO_SPLIT_PIPE8_MIN");
    c->p2_min8 = pm8 ? atof(pm8) : 0.99;
    if (c->p2_min8 < 0.0) c->p2_min8 = 0.0;
    if (c->p2_min8 > 1.0) c->p2_min8 = 1.0;
    c->pipe2 = c->p2_depth >= 2;
    c->a->activate();
    CK(cudaMalloc(&c->astate, c->a->state_bytes()));
    CK(cudaMallocHost(&c->rbuf, (size_t)c->hc * 4 * 8));
    c->p2_before = c->astate;
    if (c->pipe2) {
        CK(cudaMalloc(&c->astate2, c->a->state_bytes()));
        fprintf(stderr, "solo_split: pipeline verify depth up to %d (adaptive min %.2f/%.2f/%.2f/%.2f/%.2f/%.2f/%.2f)\n",
                c->p2_depth, c->p2_min, c->p2_min3, c->p2_min4, c->p2_min5, c->p2_min6, c->p2_min7, c->p2_min8);
    }
    fprintf(stderr, "solo_split: pipeline speculation on, A state %.1f MB\n", c->a->state_bytes() / 1e6);
}

// Multi-token A forwards use the deferred verification path (and commit the whole speculative chain at once)
// so the recurrent state matches the sequential single-token path bit for bit.
static inline void pipe2_a_forward(SplitCtx* c, const int* tok, int n, int pos, bool no_lead_sync) {
    c->a->forward(tok, n, pos, nullptr, false, n > 1, no_lead_sync);
    if (n > 1) c->a->commit(n);
}

// Maximum chain length the current acceptance estimate allows (1, 2 or 3).
static inline int pipe2_want_depth(const SplitCtx* c) {
    int want = 1;
    if (c->p2_depth >= 2 && c->p2_acc >= c->p2_min) want = 2;
    if (c->p2_depth >= 3 && c->p2_acc >= c->p2_min3) want = 3;
    if (c->p2_depth >= 4 && c->p2_acc >= c->p2_min4) want = 4;
    if (c->p2_depth >= 5 && c->p2_acc >= c->p2_min5) want = 5;
    if (c->p2_depth >= 6 && c->p2_acc >= c->p2_min6) want = 6;
    if (c->p2_depth >= 7 && c->p2_acc >= c->p2_min7) want = 7;
    if (c->p2_depth >= 8 && c->p2_acc >= c->p2_min8) want = 8;
    return want;
}

// Return A to the committed sequence position before a prefill/force/reset changes the input.
static void pipe_rollback(SplitCtx* c) {
    if (!c->pipe) return;
    if (c->pipe2) {
        if (c->chain_n > 0 && c->p2_before) {
            c->a->activate();
            c->a->load_state_dev(c->p2_before);
        }
        c->chain_n = 0;
        c->a_spec = false;
        return;
    }
    if (c->a_spec) {
        c->a->activate();
        c->a->load_state_dev(c->astate);
        c->a_spec = false;
    }
}

static inline SnapKey snap_make_key(const Hash128& h, bool stage_a) {
    return SnapKey{h.a, h.b, (uint8_t)(stage_a ? 0 : 1)};
}

static uint8_t* snap_host_data(SplitCtx* c, bool stage_a, int slot) {
    if (c->snap_direct) {
        const auto& v = stage_a ? c->snap_buf_a : c->snap_buf_b;
        return slot >= 0 && slot < (int)v.size() && v[slot] ? v[slot]->data : nullptr;
    }
    return (stage_a ? c->snap_a : c->snap_b)[slot];
}

// For the direct (multi-slot) path the shared buffer carries validity; the per-slot byte mirrors it for
// the older single-slot code paths and for the small debug print.
static bool snap_host_is_ok(SplitCtx* c, bool stage_a, int slot) {
    if (c->snap_direct) {
        const auto& v = stage_a ? c->snap_buf_a : c->snap_buf_b;
        return slot >= 0 && slot < (int)v.size() && v[slot] && v[slot]->host_ok;
    }
    return slot >= 0 && slot < (int)(stage_a ? c->snap_a_host_ok : c->snap_b_host_ok).size() &&
           (stage_a ? c->snap_a_host_ok : c->snap_b_host_ok)[slot] != 0;
}

static void snap_assign_buf(SplitCtx* c, bool stage_a, int slot, const std::shared_ptr<SnapBuf>& b) {
    if (slot < 0) return;
    if (stage_a) {
        if (slot < (int)c->snap_buf_a.size()) c->snap_buf_a[slot] = b;
        if (slot < (int)c->snap_a.size()) c->snap_a[slot] = b ? b->data : nullptr;
        if (slot < (int)c->snap_a_host_ok.size()) c->snap_a_host_ok[slot] = (b && b->host_ok) ? 1 : 0;
    } else {
        if (slot < (int)c->snap_buf_b.size()) c->snap_buf_b[slot] = b;
        if (slot < (int)c->snap_b.size()) c->snap_b[slot] = b ? b->data : nullptr;
        if (slot < (int)c->snap_b_host_ok.size()) c->snap_b_host_ok[slot] = (b && b->host_ok) ? 1 : 0;
    }
}

static std::shared_ptr<SnapBuf> snap_pool_find(SplitCtx* c, const Hash128& h, bool stage_a) {
    if (!c->snap_dedup) return nullptr;
    auto& pool = c->sh->snap_pool;
    auto it = pool.find(snap_make_key(h, stage_a));
    if (it == pool.end()) return nullptr;
    auto b = it->second.lock();
    if (!b) { pool.erase(it); return nullptr; }
    return b;  // a shared identity: host_ok false means it is only backed by hot stages for now
}

static void snap_pool_prune(SplitCtx* c) {
    auto& pool = c->sh->snap_pool;
    for (auto it = pool.begin(); it != pool.end();) {
        if (it->second.expired()) it = pool.erase(it);
        else ++it;
    }
}

static void snap_pool_insert(SplitCtx* c, const Hash128& h, bool stage_a, const std::shared_ptr<SnapBuf>& b) {
    if (!c->snap_dedup || !b) return;
    auto& pool = c->sh->snap_pool;
    pool[snap_make_key(h, stage_a)] = b;
    if (pool.size() > (size_t)c->sh->slots * (size_t)c->snap_n * 4 + 16) snap_pool_prune(c);
}

static std::shared_ptr<SnapBuf> snap_buf_new(SplitCtx* c) {
    auto* st = &c->sh->snap_stats;
    ++st->live;
    return std::shared_ptr<SnapBuf>(new SnapBuf{nullptr, 0, false}, [st](SnapBuf* x) {
        if (x->data) {
            const size_t bytes = x->bytes;
            cudaFreeHost(x->data);
            st->bytes_live -= bytes;
            st->bytes_free_total += bytes;
            ++st->frees;
        }
        --st->live;
        delete x;
    });
}

// Allocate the pinned host bytes only when a hot stage has to leave the GPU.
static bool snap_buf_ensure(SplitCtx* c, SnapBuf& b, size_t bytes) {
    if (b.data) return true;
    uint8_t* p = nullptr;
    cudaError_t e = cudaMallocHost(&p, bytes);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        ++c->sh->snap_stats.alloc_fails;
        return false;
    }
    b.data = p;
    b.bytes = bytes;
    auto* st = &c->sh->snap_stats;
    st->bytes_live += bytes;
    st->bytes_alloc_total += bytes;
    ++st->allocs;
    return true;
}

static bool snap_hash_live_elsewhere(SplitCtx* c, const Hash128& h, int skip_slot) {
    for (int hh = 0; hh < c->sh->slots; ++hh) {
        if (hh == c->slot) continue;  // an identical hash in another worker is what the shared pool saves
        SplitCtx* o = c->sh->handles[hh];
        if (!o) continue;
        for (int i = 0; i < o->snap_n; ++i) {
            if (o->snap_pos[i] == (size_t)-1) continue;
            if (o->snap_h[i].a == h.a && o->snap_h[i].b == h.b) return true;
        }
    }
    (void)skip_slot;
    return false;
}

// Invalidate one snapshot without releasing its hot stages (caller owns those). Used when a lazy host
// allocation fails: the snapshot is dropped instead of leaving a state that has no backing copy.
static void snap_invalidate_slot(SplitCtx* h, int i) {
    if (i < 0 || i >= h->snap_n) return;
    if (i < (int)h->snap_a_host_ok.size()) h->snap_a_host_ok[i] = 0;
    if (i < (int)h->snap_b_host_ok.size()) h->snap_b_host_ok[i] = 0;
    snap_assign_buf(h, true, i, nullptr);
    snap_assign_buf(h, false, i, nullptr);
    h->snap_pos[i] = (size_t)-1;
    h->snap_h[i] = Hash128{0, 0};
    h->snap_img[i] = 0;
    h->snap_periodic[i] = 0;
    if (i < (int)h->snap_bad.size()) h->snap_bad[i] = 1;
    h->snap_ts[i] = 0;
    if (h->snap_kv && h->kv_ok) {
        h->kv_a[i].drop();
        h->kv_b[i].drop();
        h->kv_ok[i].store(0, std::memory_order_relaxed);
    }
}

static void materialize_stage_host(SplitCtx* c, int h, int r, bool stage_a) {
    SplitShared& sh = *c->sh;
    SplitCtx* oh = sh.handles[h];
    if (!oh) return;
    const int slot = stage_a ? sh.a_hot_slot[h][r] : sh.b_hot_slot[h][r];
    if (slot < 0 || slot >= oh->snap_n) return;
    if (oh->snap_pos[slot] == (size_t)-1) return;
    if (snap_host_is_ok(oh, stage_a, slot)) return;
    uint8_t* stage = stage_a ? sh.a_stage[h][r] : sh.b_stage[h][r];
    if (!stage) return;
    Model* m = stage_a ? oh->a : oh->b;
    m->activate();
    m->sync_state_stream();
    if (oh->snap_direct) {
        ++sh.snap_stats.materialize;
        auto& bv = stage_a ? oh->snap_buf_a : oh->snap_buf_b;
        std::shared_ptr<SnapBuf> buf = (slot >= 0 && slot < (int)bv.size()) ? bv[slot] : nullptr;
        if (!buf) {  // slot created without an identity (only possible on a legacy path)
            buf = snap_buf_new(oh);
            snap_assign_buf(oh, stage_a, slot, buf);
            if (oh->snap_dedup) snap_pool_insert(oh, oh->snap_h[slot], stage_a, buf);
        }
        if (buf->host_ok) return;
        const size_t bytes = stage_a ? oh->a->state_bytes() : oh->b->state_bytes();
        if (!snap_buf_ensure(oh, *buf, bytes)) {
            if (oh->snap_dedup_debug)
                fprintf(stderr, "solo_snap_dedup: host alloc failed (%zu bytes), dropping slot=%d stage=%c worker=%d\n",
                        bytes, slot, stage_a ? 'A' : 'B', h);
            snap_invalidate_slot(oh, slot);
            return;
        }
        cudaStream_t st = stage_a ? sh.a_copy[h] : sh.b_copy[h];
        CK(cudaMemcpyAsync(buf->data, stage, bytes, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        buf->host_ok = true;
        if (stage_a) { if (slot < (int)oh->snap_a_host_ok.size()) oh->snap_a_host_ok[slot] = 1; }
        else { if (slot < (int)oh->snap_b_host_ok.size()) oh->snap_b_host_ok[slot] = 1; }
        if (oh->snap_dedup_debug)
            fprintf(stderr, "solo_snap_dedup: materialize worker=%d slot=%d stage=%c bytes=%zu live=%llu\n",
                    h, slot, stage_a ? 'A' : 'B', bytes, (unsigned long long)sh.snap_stats.bytes_live.load());
        return;
    }
    uint8_t* dst = (stage_a ? oh->snap_a : oh->snap_b)[slot];
    cudaStream_t st = stage_a ? sh.a_copy[h] : sh.b_copy[h];
    CK(cudaMemcpyAsync(dst, stage, m->state_bytes(), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    if (stage_a) { if (slot < (int)oh->snap_a_host_ok.size()) oh->snap_a_host_ok[slot] = 1; }
    else { if (slot < (int)oh->snap_b_host_ok.size()) oh->snap_b_host_ok[slot] = 1; }
}

static void release_b_stage(SplitCtx* c, int h, int r, bool keep_host = true) {
    if (h < 0 || h > 1 || r < 0 || r >= kHotB) return;
    SplitShared& sh = *c->sh;
    if (!sh.b_stage[h][r]) {
        sh.b_hot_slot[h][r] = -1;
        return;
    }
    if (keep_host) materialize_stage_host(c, h, r, false);
    if (sh.b_copy[h]) cudaStreamSynchronize(sh.b_copy[h]);
    c->b->vmm_stage_release(h * kHotB + r);
    sh.b_stage[h][r] = nullptr;
    sh.b_used[h] = false;
    sh.b_hot_slot[h][r] = -1;
}

static void release_a_stage(SplitCtx* c, int h, int r, bool keep_host = true) {
    if (h < 0 || h > 1 || r < 0 || r >= kHotA) return;
    SplitShared& sh = *c->sh;
    if (!sh.a_stage[h][r]) {
        sh.a_hot_slot[h][r] = -1;
        return;
    }
    if (keep_host) materialize_stage_host(c, h, r, true);
    if (sh.a_copy[h]) cudaStreamSynchronize(sh.a_copy[h]);
    c->a->vmm_stage_release(16 + h * kHotA + r);
    sh.a_stage[h][r] = nullptr;
    sh.a_used[h] = false;
    sh.a_hot_slot[h][r] = -1;
}

static void drop_snapshot_slot(SplitCtx* h, int i) {
    for (int r = 0; r < kHotB; ++r)
        if (h->sh->b_hot_slot[h->slot][r] == i) release_b_stage(h, h->slot, r, false);
    for (int r = 0; r < kHotA; ++r)
        if (h->sh->a_hot_slot[h->slot][r] == i) release_a_stage(h, h->slot, r, false);
    snap_assign_buf(h, true, i, nullptr);
    snap_assign_buf(h, false, i, nullptr);
    if (i < (int)h->snap_a_host_ok.size()) h->snap_a_host_ok[i] = 0;
    if (i < (int)h->snap_b_host_ok.size()) h->snap_b_host_ok[i] = 0;
    h->snap_pos[i] = (size_t)-1;
    h->snap_h[i] = Hash128{0, 0};
    h->snap_img[i] = 0;
    h->snap_periodic[i] = 0;
    if (i < (int)h->snap_bad.size()) h->snap_bad[i] = 1;
    h->snap_ts[i] = 0;
    if (h->snap_kv && h->kv_ok) {
        h->kv_a[i].drop();
        h->kv_b[i].drop();
        h->kv_ok[i].store(0, std::memory_order_relaxed);
    }
}
static int keep_len_for_slot(SplitCtx* h) {
    int keep = h->pos;
    if (h->snap_kv && h->snap_n > 0 && h->kv_ok)
        for (int i = 0; i < h->snap_n; ++i)
            if (h->snap_pos[i] != (size_t)-1 && h->kv_ok[i].load(std::memory_order_relaxed))
                keep = std::max(keep, (int)h->snap_pos[i]);
    return keep;
}
static bool pool_exhausted(const std::exception& e) {
    return std::strstr(e.what(), "unified KV pool exhausted") != nullptr;
}
static void ensure_shared_kv(SplitCtx* c, size_t target) {
    target = std::min(target, (size_t)c->a->opt.max_ctx);
    auto ensure = [&]() {
        c->a->ensure_kv(c->slot, target);
        c->b->ensure_kv(c->slot, target);
    };
    try { ensure(); return; } catch (const std::exception& e) { if (!pool_exhausted(e)) throw; }
    for (;;) {  // release the oldest hot A/B stage first; snapshots keep their host state
        int bh = -1, br = -1, kind = -1; uint64_t bt = ~0ull;
        for (int h = 0; h < c->sh->slots; ++h) {
            for (int r = 0; r < kHotB; ++r) {
                if (!c->sh->b_stage[h][r]) continue;
                const int hs = c->sh->b_hot_slot[h][r];
                const uint64_t ts = (hs >= 0 && c->sh->handles[h] && hs < c->sh->handles[h]->snap_n)
                                        ? c->sh->handles[h]->snap_ts[hs] : 0;
                if (ts < bt) { bt = ts; bh = h; br = r; kind = 0; }
            }
            for (int r = 0; r < kHotA; ++r) {
                if (!c->sh->a_stage[h][r]) continue;
                const int hs = c->sh->a_hot_slot[h][r];
                const uint64_t ts = (hs >= 0 && c->sh->handles[h] && hs < c->sh->handles[h]->snap_n)
                                        ? c->sh->handles[h]->snap_ts[hs] : 0;
                if (ts < bt) { bt = ts; bh = h; br = r; kind = 1; }
            }
        }
        if (bh < 0) break;
        if (kind == 0) release_b_stage(c, bh, br); else release_a_stage(c, bh, br);
        try { ensure(); return; } catch (const std::exception& e) { if (!pool_exhausted(e)) throw; }
    }
    for (;;) {
        SplitCtx* victim = nullptr; int vi = -1; uint64_t vts = ~0ull;
        for (int h = 0; h < c->sh->slots; ++h) {
            SplitCtx* o = c->sh->handles[h];
            if (!o) continue;
            for (int i = 0; i < o->snap_n; ++i)
                if (o->snap_pos[i] != (size_t)-1 && o->snap_ts[i] < vts) {
                    vts = o->snap_ts[i]; victim = o; vi = i;
                }
        }
        if (!victim) break;
        drop_snapshot_slot(victim, vi);
        size_t mx = 0;
        for (int i = 0; i < victim->snap_n; ++i)
            if (victim->snap_pos[i] != (size_t)-1) mx = std::max(mx, victim->snap_pos[i]);
        victim->snap_max = mx;
        for (int h = 0; h < c->sh->slots; ++h) {
            SplitCtx* o = c->sh->handles[h];
            if (!o) continue;
            const int keep = keep_len_for_slot(o);
            o->a->trim_kv(o->slot, (size_t)keep);
            o->b->trim_kv(o->slot, (size_t)keep);
        }
        try { ensure(); return; } catch (const std::exception& e) { if (!pool_exhausted(e)) throw; }
    }
    ensure();
}

static void kv_mark_dead(SplitCtx* c, bool stage_a, int slot) {
    ++c->snap_evictions;
    if (slot < c->snap_period_n) ++c->snap_periodic_evictions; else ++c->snap_end_evictions;
    if (c->snap_debug)
        fprintf(stderr, "solo_snap: kv_dead stage=%c slot=%d pos=%lld bytes=%zu\n", stage_a ? 'A' : 'B', slot,
                (long long)c->snap_pos[slot], (stage_a ? c->kv_a : c->kv_b)[slot].bytes);
    c->kv_ok[slot].store(0, std::memory_order_relaxed);
    auto& kvs = stage_a ? c->kv_a : c->kv_b;
    kvs[slot].drop();
}

static void kv_append(SnapKV& kv, int pos, const uint8_t* data, int n, size_t rb) {
    const size_t add = (size_t)n * rb;
    if (!add) return;
    auto buf = std::make_shared<std::vector<uint8_t>>(data, data + add);
    kv.chunks.push_back({pos, buf, 0, add});
    kv.bytes += add;
}

static void kv_append_shared(SnapKV& kv, int pos, const std::shared_ptr<std::vector<uint8_t>>& buf,
                             size_t off, int n, size_t rb) {
    if (n <= 0) return;
    kv.chunks.push_back({pos, buf, off, (size_t)n * rb});
    kv.bytes += (size_t)n * rb;
}


static size_t kv_stage_used(SplitCtx* c, bool stage_a) {
    auto& kvs = stage_a ? c->kv_a : c->kv_b;
    size_t t = 0;
    for (const auto& kv : kvs) t += kv.bytes;
    return t;
}

// The backup budget is global per stage: evict the oldest live snapshots (they stop being reusable) to fit.
// Periodic copies are evicted before end-of-prompt snapshots: the latter are what a conversation continues from.
static void kv_make_room(SplitCtx* c, bool stage_a, size_t need, int keep_slot, int protect_slot = -1) {
    auto& kvs = stage_a ? c->kv_a : c->kv_b;
    while (kv_stage_used(c, stage_a) + need > c->kv_budget) {
        int oldest = -1;
        uint64_t ts = ~0ull;
        for (int pass = 0; pass < 2 && oldest < 0; ++pass) {
            for (int i = 0; i < c->snap_n; ++i) {
                if (i == keep_slot || i == protect_slot) continue;
                if (!c->kv_ok[i].load(std::memory_order_relaxed) || kvs[i].bytes == 0) continue;
                if (pass == 0 && !c->snap_periodic[i]) continue;
                if (c->snap_ts[i] < ts) { ts = c->snap_ts[i]; oldest = i; }
            }
        }
        if (oldest < 0) break;
        kv_mark_dead(c, stage_a, oldest);
    }
}

// Before a stage writes K/V rows [pos0, pos0+n), copy rows that live snapshots still need into their host backups.
static void kv_before_write(SplitCtx* c, bool stage_a, int pos0, int n, int protect_slot = -1);

// Blocks b with completion token 4b+3 in [b0,b1) are overwritten by an indexer update. Complete blocks of a snapshot
// (4b+3 < snap_pos) keep their pooled keys; an open tail block is covered by the raw ring in the snapshot state.
static void pk_before_write_blocks(SplitCtx* c, bool stage_a, int b0, int b1, int protect_slot = -1) {
    if (!c->snap_kv || c->snap_n <= 0 || b1 <= b0) return;
    Model* m = stage_a ? c->a : c->b;
    const size_t pb = m->idx_block_bytes();
    if (!pb) return;
    auto& kvs = stage_a ? c->kv_a : c->kv_b;
    for (int i = 0; i < c->snap_n; ++i) {
        if (i == protect_slot) continue;
        if (!c->kv_ok[i].load(std::memory_order_relaxed)) continue;
        const size_t sp = c->snap_pos[i];
        if (sp == (size_t)-1) continue;
        const int nb = (int)(sp / 4);  // complete 4-token blocks in the snapshot
        const int lo = std::max(0, b0), hi = std::min(b1, nb);
        if (lo >= hi) continue;
        SnapKV& kv = kvs[i];
        if (kv.valid_pk.size() < ((size_t)c->kv_bits / 4 + 1 + 7) / 8) kv.valid_pk.assign(((size_t)c->kv_bits / 4 + 1 + 7) / 8, 0);
        int b = lo;
        while (b < hi) {
            if (!kv_bit(kv.valid_pk, (size_t)b)) { ++b; continue; }
            int r = b + 1;
            while (r < hi && kv_bit(kv.valid_pk, (size_t)r)) ++r;
            const size_t add = (size_t)(r - b) * pb;
            kv_make_room(c, stage_a, add, i, protect_slot);
            if (kv_stage_used(c, stage_a) + add > c->kv_budget) { kv_mark_dead(c, stage_a, i); break; }
            auto buf = std::make_shared<std::vector<uint8_t>>(add);
            m->idx_save_blocks(b, r, buf->data());
            kv.pk_chunks.push_back({b, buf, 0, add});
            kv.bytes += add;
            for (int q = b; q < r; ++q) kv_set_bit(kv.valid_pk, (size_t)q, false);
            b = r;
        }
    }
}

static void kv_before_write_impl(SplitCtx* c, bool stage_a, int pos0, int n, int protect_slot = -1) {
    if (!c->snap_kv || c->snap_n <= 0 || n <= 0 || pos0 < 0) return;
    if (c->snap_max <= (size_t)pos0) return;  // no live snapshot needs rows from pos0 on
    // Pooled indexer keys: idx_pool writes block b when token 4b+3 is seen, so [pos0, pos0+n) completes blocks
    // [pos0/4, (pos0+n)/4). Back them up before the write loses the snapshot's keys.
    const int pb0 = pos0 / 4, pb1 = (pos0 + n) / 4;
    if (pb1 > pb0) pk_before_write_blocks(c, stage_a, pb0, pb1, protect_slot);
    Model* m = stage_a ? c->a : c->b;
    auto& kvs = stage_a ? c->kv_a : c->kv_b;
    const size_t rb = stage_a ? c->kv_token_a : c->kv_token_b;
    if (!rb) return;
    const size_t a0 = (size_t)pos0, b0 = a0 + (size_t)n;
    if (n == 1) {
        std::vector<int> need;
        for (int i = 0; i < c->snap_n; ++i) {
            if (i == protect_slot) continue;
            if (!c->kv_ok[i].load(std::memory_order_relaxed)) continue;
            if (c->snap_pos[i] == (size_t)-1 || c->snap_pos[i] <= a0) continue;
            if (kv_bit(kvs[i].valid, a0)) need.push_back(i);
        }
        kv_make_room(c, stage_a, rb, -1, protect_slot);
        if (kv_stage_used(c, stage_a) + rb > c->kv_budget) { for (int i : need) kv_mark_dead(c, stage_a, i); return; }
        std::vector<uint8_t> tmp(rb);
        m->kv_save_rows((int)a0, 1, tmp.data());
        for (int i : need) {
            if (!c->kv_ok[i].load(std::memory_order_relaxed)) continue;
            if (kv_stage_used(c, stage_a) + rb > c->kv_budget) { kv_mark_dead(c, stage_a, i); continue; }
            kv_append(kvs[i], (int)a0, tmp.data(), 1, rb);
            kv_set_bit(kvs[i].valid, a0, false);
        }
        return;
    }
    // Fast path: copy every overwritten row once, then distribute it to all live snapshots that need it.
    // The legacy per-snapshot loop below is kept as a fallback when the write would require evictions.
    size_t need = 0, max_end = a0;
    for (int i = 0; i < c->snap_n; ++i) {
        if (i == protect_slot || !c->kv_ok[i].load(std::memory_order_relaxed)) continue;
        const size_t sp = c->snap_pos[i];
        if (sp == (size_t)-1 || sp <= a0) continue;
        const size_t end = std::min(b0, sp);
        for (size_t p = a0; p < end; ++p)
            if (kv_bit(kvs[i].valid, p)) need += rb;
        if (end > max_end) max_end = end;
    }
    if (need == 0) return;
    if (kv_stage_used(c, stage_a) + need <= c->kv_budget) {
        struct Act { int i; size_t end; };
        std::vector<Act> acts;
        const size_t span = max_end - a0;
        std::vector<uint8_t> uni((span + 7) / 8, 0);
        for (int i = 0; i < c->snap_n; ++i) {
            if (i == protect_slot || !c->kv_ok[i].load(std::memory_order_relaxed)) continue;
            const size_t sp = c->snap_pos[i];
            if (sp == (size_t)-1 || sp <= a0) continue;
            const size_t end = std::min(b0, sp);
            acts.push_back({i, end});
            for (size_t p = a0; p < end; ++p)
                if (kv_bit(kvs[i].valid, p)) kv_set_bit(uni, p - a0, true);
        }
        size_t p = 0;
        while (p < span) {
            if (!kv_bit(uni, p)) { ++p; continue; }
            size_t r = p + 1;
            while (r < span && kv_bit(uni, r)) ++r;
            const size_t len = r - p, add = len * rb;
            auto buf = std::make_shared<std::vector<uint8_t>>(add);
            m->kv_save_rows((int)(a0 + p), (int)len, buf->data());
            for (const auto& ac : acts) {
                auto& kv = kvs[ac.i];
                size_t q = p;
                while (q < r) {
                    if (!kv_bit(kv.valid, a0 + q)) { ++q; continue; }
                    size_t q2 = q + 1;
                    while (q2 < r && kv_bit(kv.valid, a0 + q2)) ++q2;
                    const size_t sublen = q2 - q;
                    kv_append_shared(kv, (int)(a0 + q), buf, (q - p) * rb, (int)sublen, rb);
                    for (size_t z = q; z < q2; ++z) kv_set_bit(kv.valid, a0 + z, false);
                    q = q2;
                }
            }
            p = r;
        }
        return;
    }

    for (int i = 0; i < c->snap_n; ++i) {
        if (i == protect_slot) continue;
        if (!c->kv_ok[i].load(std::memory_order_relaxed)) continue;
        const size_t sp = c->snap_pos[i];
        if (sp == (size_t)-1 || sp <= a0) continue;
        const size_t end = std::min(b0, sp);
        size_t p = a0;
        while (p < end) {
            if (!kv_bit(kvs[i].valid, p)) { ++p; continue; }
            size_t r = p + 1;
            while (r < end && kv_bit(kvs[i].valid, r)) ++r;
            const size_t len = r - p, add = len * rb;
            kv_make_room(c, stage_a, add, i, protect_slot);
            if (kv_stage_used(c, stage_a) + add > c->kv_budget) { kv_mark_dead(c, stage_a, i); break; }
            std::vector<uint8_t> tmp(add);
            m->kv_save_rows((int)p, (int)len, tmp.data());
            kv_append(kvs[i], (int)p, tmp.data(), (int)len, rb);
            for (size_t q = p; q < r; ++q) kv_set_bit(kvs[i].valid, q, false);
            p = r;
        }
    }
}

static void kv_restore_impl(SplitCtx* c, bool stage_a, int slot) {
    if (!c->snap_kv) return;
    Model* m = stage_a ? c->a : c->b;
    auto& kv = (stage_a ? c->kv_a : c->kv_b)[slot];
    const size_t rb = stage_a ? c->kv_token_a : c->kv_token_b;
    if (!rb) return;
    for (size_t ci = 0; ci < kv.chunks.size(); ++ci) {
        KVChunk& ch = kv.chunks[ci];
        if (!ch.buf || ch.off > ch.buf->size() || ch.len > ch.buf->size() - ch.off) continue;
        const int n = (int)(ch.len / rb);
        if (n <= 0) continue;
        kv_before_write(c, stage_a, ch.pos, n, slot);
        m->kv_load_rows(ch.pos, n, ch.buf->data() + ch.off);
    }
    const size_t sp = c->snap_pos[slot];
    if (kv.valid.size() < (c->kv_bits + 7) / 8) kv.valid.assign((c->kv_bits + 7) / 8, 0);
    for (size_t p = 0; p < sp; ++p) kv_set_bit(kv.valid, p, true);
    const size_t pbytes = ((size_t)c->kv_bits / 4 + 1 + 7) / 8;
    const size_t pb = m->idx_block_bytes();
    if (pb) {
        for (const PKChunk& ch : kv.pk_chunks) {
            if (!ch.buf || ch.off > ch.buf->size() || ch.len > ch.buf->size() - ch.off) continue;
            const int nb = (int)(ch.len / pb);
            if (nb <= 0) continue;
            pk_before_write_blocks(c, stage_a, ch.b, ch.b + nb, slot);
            m->idx_load_blocks(ch.b, ch.b + nb, ch.buf->data() + ch.off);
        }
    }
    if (kv.valid_pk.size() < pbytes) kv.valid_pk.assign(pbytes, 0);
    const int nb = (int)(sp / 4);
    for (int b = 0; b < nb; ++b) kv_set_bit(kv.valid_pk, (size_t)b, true);
    kv.chunks.clear();
    kv.pk_chunks.clear();
    kv.bytes = 0;
}

static void kv_save_snapshot_impl(SplitCtx* c, int slot, size_t n) {
    if (!c->snap_kv) return;
    if ((size_t)n > c->snap_max) c->snap_max = (size_t)n;
    const size_t bytes = (c->kv_bits + 7) / 8;
    const size_t pbytes = ((size_t)c->kv_bits / 4 + 1 + 7) / 8;
    for (int st = 0; st < 2; ++st) {
        SnapKV& kv = (st == 0 ? c->kv_a : c->kv_b)[slot];
        kv.chunks.clear();
        kv.pk_chunks.clear();
        kv.bytes = 0;
        kv.valid.assign(bytes, 0);
        kv.valid_pk.assign(pbytes, 0);
        for (size_t p = 0; p < n; ++p) kv_set_bit(kv.valid, p, true);
        for (size_t b = 0; b < n / 4; ++b) kv_set_bit(kv.valid_pk, b, true);
    }
    c->kv_ok[slot].store(1, std::memory_order_relaxed);
}

static inline double snap_now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void kv_before_write(SplitCtx* c, bool stage_a, int pos0, int n, int protect_slot) {
    const double t0 = c->snap_time ? snap_now_s() : 0.0;
    kv_before_write_impl(c, stage_a, pos0, n, protect_slot);
    if (c->snap_time) {
        c->snap_before_s += snap_now_s() - t0;
        ++c->snap_before_calls;
        if (n > 0) c->snap_rows += (unsigned long long)n;
    }
}
static void kv_restore(SplitCtx* c, bool stage_a, int slot) {
    const double t0 = c->snap_time ? snap_now_s() : 0.0;
    kv_restore_impl(c, stage_a, slot);
    if (c->snap_time) { c->snap_restore_s += snap_now_s() - t0; ++c->snap_restore_calls; }
}
static void kv_save_snapshot(SplitCtx* c, int slot, size_t n) {
    const double t0 = c->snap_time ? snap_now_s() : 0.0;
    kv_save_snapshot_impl(c, slot, n);
    if (c->snap_time) { c->snap_save_s += snap_now_s() - t0; ++c->snap_save_calls; }
}

static void kv_prune_dead(SplitCtx* c) {
    if (!c->snap_kv) return;
    for (int i = 0; i < c->snap_n; ++i)
        if (c->snap_pos[i] != (size_t)-1 && c->kv_ok[i].load(std::memory_order_relaxed) == 0) {
            c->snap_pos[i] = (size_t)-1;
            c->kv_a[i].drop();
            c->kv_b[i].drop();
        }
}

static void snap_save(SplitCtx* c, bool stage_a, int slot, const Hash128& hash) {
    if (slot >= 0 && slot < (int)c->snap_bad.size() && !stage_a && c->snap_bad[slot]) return;
    if (slot >= 0 && slot < (int)c->snap_h.size()) c->snap_h[slot] = hash;
    if (slot >= 0 && slot < (int)c->snap_bad.size() && stage_a) c->snap_bad[slot] = 0;
    if (stage_a) {
        ++c->sh->snap_stats.saves;
        if (c->snap_dedup && snap_hash_live_elsewhere(c, hash, slot))
            ++c->sh->snap_stats.hash_dups;
    }
    Model* m = stage_a ? c->a : c->b;
    m->activate();
    if (c->snap_direct) {
        const int h = c->slot;
        SplitShared& sh = *c->sh;
        const int K = stage_a ? kHotA : kHotB;
        std::shared_ptr<SnapBuf> buf;
        if (c->snap_dedup) {
            buf = snap_pool_find(c, hash, stage_a);
            if (buf) ++sh.snap_stats.save_hits;
            else ++sh.snap_stats.save_misses;
        }
        if (!buf) {
            buf = snap_buf_new(c);
            if (c->snap_dedup) snap_pool_insert(c, hash, stage_a, buf);
        }
        // Share the identity before deciding where the bytes live: host_ok false is valid while this
        // slot (and any other reference) keeps its own hot GPU stage.
        snap_assign_buf(c, stage_a, slot, buf);
        if (c->snap_dedup_debug && c->snap_dedup)
            fprintf(stderr, "solo_snap_dedup: save-%s worker=%d slot=%d stage=%c host=%d hash=%016llx%016llx live=%llu\n",
                    buf->host_ok ? "hit" : "share", h, slot, stage_a ? 'A' : 'B', (int)buf->host_ok,
                    (unsigned long long)hash.a, (unsigned long long)hash.b,
                    (unsigned long long)sh.snap_stats.bytes_live.load());
        if (buf->host_ok) {
            for (int r = 0; r < K; ++r) {
                const int hs = stage_a ? sh.a_hot_slot[h][r] : sh.b_hot_slot[h][r];
                if (hs == slot) {
                    if (stage_a) release_a_stage(c, h, r, false);
                    else release_b_stage(c, h, r, false);
                }
            }
            return;
        }
        auto save_direct_host = [&]() {
            const size_t bytes = stage_a ? c->a->state_bytes() : c->b->state_bytes();
            if (!snap_buf_ensure(c, *buf, bytes)) {
                if (c->snap_dedup_debug)
                    fprintf(stderr, "solo_snap_dedup: host alloc failed (%zu bytes), dropping slot=%d stage=%c worker=%d\n",
                            bytes, slot, stage_a ? 'A' : 'B', h);
                snap_invalidate_slot(c, slot);
                return;
            }
            m->save_state(buf->data);
            buf->host_ok = true;
            if (stage_a) { if (slot < (int)c->snap_a_host_ok.size()) c->snap_a_host_ok[slot] = 1; }
            else { if (slot < (int)c->snap_b_host_ok.size()) c->snap_b_host_ok[slot] = 1; }
        };
        int r = -1;
        if (stage_a) {
            for (int j = 0; j < K; ++j) if (sh.a_hot_slot[h][j] == slot) { r = j; break; }
            if (r < 0) for (int j = 0; j < K; ++j) if (sh.a_hot_slot[h][j] < 0) { r = j; break; }
            if (r < 0) {
                uint64_t old_ts = ~0ull;
                for (int j = 0; j < K; ++j) {
                    const int hs = sh.a_hot_slot[h][j];
                    const uint64_t ts = (hs >= 0 && hs < c->snap_n) ? c->snap_ts[hs] : 0;
                    if (ts < old_ts) { old_ts = ts; r = j; }
                }
            }
            if (r < 0) r = 0;
            if (!sh.a_stage[h][r])
                sh.a_stage[h][r] = (uint8_t*)m->vmm_stage_map(16 + h * kHotA + r, m->state_bytes());
            if (!sh.a_stage[h][r]) { save_direct_host(); return; }
            const int old = sh.a_hot_slot[h][r];
            if (old >= 0 && old != slot) materialize_stage_host(c, h, r, true);
            m->save_state_dev(sh.a_stage[h][r]);
            sh.a_hot_slot[h][r] = slot;
            return;
        } else {
            for (int j = 0; j < K; ++j) if (sh.b_hot_slot[h][j] == slot) { r = j; break; }
            if (r < 0) for (int j = 0; j < K; ++j) if (sh.b_hot_slot[h][j] < 0) { r = j; break; }
            if (r < 0) {
                uint64_t old_ts = ~0ull;
                for (int j = 0; j < K; ++j) {
                    const int hs = sh.b_hot_slot[h][j];
                    const uint64_t ts = (hs >= 0 && hs < c->snap_n) ? c->snap_ts[hs] : 0;
                    if (ts < old_ts) { old_ts = ts; r = j; }
                }
            }
            if (r < 0) r = 0;
            if (!sh.b_stage[h][r])
                sh.b_stage[h][r] = (uint8_t*)m->vmm_stage_map(h * kHotB + r, m->state_bytes());
            if (!sh.b_stage[h][r]) { save_direct_host(); return; }
            const int old = sh.b_hot_slot[h][r];
            if (old >= 0 && old != slot) materialize_stage_host(c, h, r, false);
            m->save_state_dev(sh.b_stage[h][r]);
            sh.b_hot_slot[h][r] = slot;
            return;
        }
    }
    uint8_t* dst = (stage_a ? c->snap_a : c->snap_b)[slot];
    if (!c->snap_host) {
        m->save_state_dev(dst);
        return;
    }
    uint8_t* stage = stage_a ? c->snap_stage_a : c->snap_stage_b;
    cudaStream_t cs = stage_a ? c->snap_copy_a : c->snap_copy_b;
    cudaEvent_t rdy = stage_a ? c->snap_ready_a : c->snap_ready_b;
    cudaEvent_t done = stage_a ? c->snap_done_a : c->snap_done_b;
    bool& used = stage_a ? c->snap_copy_used_a : c->snap_copy_used_b;
    if (used) m->wait_copy_done(done);
    m->save_state_async_host(dst, stage, cs, rdy, done);
    used = true;
    if (stage_a) {
        c->snap_stage_slot_a = slot;
        c->snap_stage_valid_a = true;
    } else {
        c->snap_stage_slot_b = slot;
        c->snap_stage_valid_b = true;
    }
}

static void snap_sync_copy(SplitCtx* c, bool stage_a) {
    if (!c->snap_host || c->snap_direct) return;
    if (stage_a) {
        c->a->activate();
        CK(cudaStreamSynchronize(c->snap_copy_a));
    } else {
        c->b->activate();
        CK(cudaStreamSynchronize(c->snap_copy_b));
    }
}

static void snap_restore_state(SplitCtx* c, bool stage_a, int slot) {
    Model* m = stage_a ? c->a : c->b;
    uint8_t* src = snap_host_data(c, stage_a, slot);
    if (!src) throw std::runtime_error("snapshot state has no host backing");
    m->activate();
    if (c->snap_host) m->load_state_async(src);  // caller synchronizes (A/B overlap in multi-slot)
    else m->load_state_dev(src);
}

extern "C" {

void* solo_split_open(const char* path, int ctx, int batch, int split) {
    try {
        auto c = std::make_unique<SplitCtx>();
        c->seq_h = {HASH_A0, HASH_B0};
        {
            const char* sh = getenv("SOLO_SNAP_HASH");
            c->snap_hash = !(sh && atoi(sh) == 0);
            c->snap_debug = env_int("SOLO_SNAP_DEBUG", 0) != 0;
            c->snap_time = env_int("SOLO_SNAP_TIME", 0) != 0;
            if (c->snap_debug) fprintf(stderr, "solo_split: snap debug on\n");
        }
        int nslots = env_int("SOLO_SPLIT_SLOTS", 1);
        if (nslots < 1) nslots = 1;
        if (nslots > 2) throw std::runtime_error("SOLO_SPLIT_SLOTS supports 1 or 2 sequences");
        auto sh = std::make_shared<SplitShared>();
        sh->slots = nslots;
        ModelOptions oa;
        oa.device = 0;
        oa.max_ctx = ctx;
        oa.max_batch = batch;
        oa.layer_begin = 0;
        oa.layer_end = split;
        oa.logit_rows = 16;
        oa.slots = nslots;
        ModelOptions ob = oa;
        ob.device = 1;
        ob.layer_begin = split;
        ob.layer_end = -1;
        ob.load_mtp = getenv("SOLO_SPLIT_MTP") && atoi(getenv("SOLO_SPLIT_MTP")) != 0;
        {
            const int mb0 = std::max(0, env_int("SOLO_VRAM_RESERVE_MB0", env_int("SOLO_VISION_RESERVE_MB", 0)));
            const int mb1 = std::max(0, env_int("SOLO_VRAM_RESERVE_MB1", 0));
            oa.reserve_extra = (size_t)mb0 << 20;
            ob.reserve_extra = (size_t)mb1 << 20;
        }
        sh->a.reset(new Model(path, oa));
        sh->b.reset(new Model(path, ob));
        c->sh = sh;
        c->slot = 0;
        c->a = sh->a.get();
        c->b = sh->b.get();
        sh->handles[0] = c.get();
        c->a->activate();
        c->b->activate();
        if (sh->slots > 1)
            fprintf(stderr, "solo_split: %d sequence slots, shared weights/scratch, dynamic unified K/V pool\n", sh->slots);
        c->mtp = c->b->opt.load_mtp;
        c->hc = c->b->hp.hc * c->b->hp.n_embd;
        {  // pipeline on by default: measured +6.9% decode over the batch lookup, tokens bit-identical
            const char* pe = getenv("SOLO_SPLIT_PIPE");
            c->pipe = !pe || atoi(pe) != 0;
        }
        pipe_setup(c.get());
        {  // prompt snapshots for prefix reuse after a divergent prompt (SOLO_SPLIT_SNAP=0 disables)
            const char* se = getenv("SOLO_SPLIT_SNAP");
            const char* sn = getenv("SOLO_SPLIT_SNAP_N");
            c->snap_direct = c->sh->slots > 1;
            int slots = sn ? atoi(sn) : (c->snap_direct ? 8 : 32);  // multi-slot: fewer end snapshots, host state only
            if (slots > 64) slots = 64;
            c->snap_n = (!se || atoi(se) != 0) && slots > 0 ? slots : 0;
            if (c->snap_n > 0) {
                const size_t za = c->a->state_bytes(), zb = c->b->state_bytes();
                c->snap_pos.assign(c->snap_n, (size_t)-1);
                c->snap_a.assign(c->snap_n, nullptr);
                c->snap_b.assign(c->snap_n, nullptr);
                c->snap_a_host_ok.assign(c->snap_n, 0);
                c->snap_b_host_ok.assign(c->snap_n, 0);
                c->snap_h.assign(c->snap_n, Hash128{0, 0});
                c->snap_img.assign(c->snap_n, 0);
                c->snap_periodic.assign(c->snap_n, 0);
                c->snap_bad.assign(c->snap_n, 0);
                c->snap_ts.assign(c->snap_n, 0);
                {
                    const int per = env_int("SOLO_SPLIT_SNAP_PERIOD_SLOTS", c->snap_direct ? 0 : c->snap_n / 4);
                    c->snap_period_n = std::max(0, std::min(per, c->snap_n - 1));
                }
                c->snap_dedup = c->snap_direct && env_int("SOLO_SNAP_DEDUP", 1) != 0;
                c->snap_dedup_debug = env_int("SOLO_SNAP_DEDUP_DEBUG", 0) != 0;
                if (c->snap_direct) {
                    c->snap_host = true;  // host state is allocated lazily per live snapshot
                    c->snap_buf_a.assign(c->snap_n, nullptr);
                    c->snap_buf_b.assign(c->snap_n, nullptr);
                }
                const bool want_host = !c->snap_direct && env_int("SOLO_SPLIT_SNAP_HOST", 1) != 0;
                if (want_host) {
                    const size_t need_host = (za + zb) * (size_t)c->snap_n;
                    const size_t avail = mem_available();
                    cudaError_t e1 = cudaErrorMemoryAllocation, e2 = cudaSuccess;
                    if (!avail || avail > need_host + ((size_t)1 << 30)) {
                        e1 = cudaMallocHost(&c->snap_host_a, za * (size_t)c->snap_n);
                        if (e1 == cudaSuccess)
                            e2 = cudaMallocHost(&c->snap_host_b, zb * (size_t)c->snap_n);
                        if (e1 == cudaSuccess && e2 == cudaSuccess) {
                            c->snap_host = true;
                            for (int i = 0; i < c->snap_n; ++i) {
                                c->snap_a[i] = c->snap_host_a + (size_t)i * za;
                                c->snap_b[i] = c->snap_host_b + (size_t)i * zb;
                            }
                            if (!c->snap_direct) {
                                c->a->activate();
                                CK(cudaMalloc(&c->snap_stage_a, za));
                                CK(cudaStreamCreateWithFlags(&c->snap_copy_a, cudaStreamNonBlocking));
                                CK(cudaEventCreateWithFlags(&c->snap_ready_a, cudaEventDisableTiming));
                                CK(cudaEventCreateWithFlags(&c->snap_done_a, cudaEventDisableTiming));
                                c->b->activate();
                                CK(cudaMalloc(&c->snap_stage_b, zb));
                                CK(cudaStreamCreateWithFlags(&c->snap_copy_b, cudaStreamNonBlocking));
                                CK(cudaEventCreateWithFlags(&c->snap_ready_b, cudaEventDisableTiming));
                                CK(cudaEventCreateWithFlags(&c->snap_done_b, cudaEventDisableTiming));
                            }
                        } else {
                            if (e1 == cudaSuccess) cudaFreeHost(c->snap_host_a);
                            c->snap_host_a = c->snap_host_b = nullptr;
                            (void)cudaGetLastError();
                            fprintf(stderr, "solo_split: host snapshot allocation failed (%s), falling back to VRAM\n",
                                    cudaGetErrorString(e1 == cudaSuccess ? e2 : e1));
                        }
                    } else {
                        fprintf(stderr, "solo_split: host RAM too low (%.0f MiB available, need %.0f MiB), %s\n",
                                avail / 1048576.0, need_host / 1048576.0,
                                c->snap_direct ? "disabling multi-slot snapshots" : "falling back to VRAM snapshots");
                    }
                }
                if (c->snap_direct && !c->snap_host) c->snap_n = 0;
                if (!c->snap_host && !c->snap_direct) {
                    c->a->activate();
                    for (int i = 0; i < c->snap_n; ++i) CK(cudaMalloc(&c->snap_a[i], za));
                    c->b->activate();
                    for (int i = 0; i < c->snap_n; ++i) CK(cudaMalloc(&c->snap_b[i], zb));
                }
                fprintf(stderr, "solo_split: %d prompt snapshots (%d periodic + %d end), A %.1f MB + B %.1f MB each, state in %s\n",
                        c->snap_n, c->snap_period_n, c->snap_n - c->snap_period_n, za / 1e6, zb / 1e6,
                        c->snap_direct ? "pinned host RAM (direct)" : (c->snap_host ? "pinned host RAM" : "VRAM"));
            }
        }
        if (c->snap_n > 0) {
            const bool streaming = c->a->kv_streaming() || c->b->kv_streaming();
            if (streaming && c->snap_hash) {
                c->snap_hash = false;
                fprintf(stderr, "solo_split: K/V streaming, content-addressed snapshots disabled\n");
            }
            c->snap_kv = c->snap_hash && !streaming;
            if (c->snap_kv) {
                c->kv_bits = (size_t)c->a->opt.max_ctx;
                c->kv_token_a = c->a->kv_token_bytes();
                c->kv_token_b = c->b->kv_token_bytes();
                int mb = env_int("SOLO_SNAP_KV_MB", 512);
                if (c->sh->slots > 1) mb = std::max(64, mb / (c->sh->slots * 2));
                if (mb < 1) mb = 1;
                c->kv_budget = (size_t)mb << 20;
                c->kv_a.resize(c->snap_n);
                c->kv_b.resize(c->snap_n);
                c->kv_ok.reset(new std::atomic<uint8_t>[c->snap_n]);
                for (int i = 0; i < c->snap_n; ++i) c->kv_ok[i].store(0, std::memory_order_relaxed);
                fprintf(stderr, "solo_split: K/V snapshot backup budget %d MB/stage, %.0f + %.0f bytes/token\n",
                        mb, c->kv_token_a / 1e3, c->kv_token_b / 1e3);
            }
        }
        c->batch = c->b->opt.max_batch;
        CK(cudaMallocHost(&c->pbuf[0], (size_t)c->batch * c->hc * 4));
        CK(cudaMallocHost(&c->pbuf[1], (size_t)c->batch * c->hc * 4));
        if (c->sh->slots > 1) {
            c->a->activate();
            for (int i = 0; i < 2; ++i) {
                CK(cudaStreamCreateWithFlags(&c->sh->a_copy[i], cudaStreamNonBlocking));
                CK(cudaEventCreateWithFlags(&c->sh->a_ready[i], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&c->sh->a_done[i], cudaEventDisableTiming));
            }
            c->b->activate();
            for (int i = 0; i < 2; ++i) {
                CK(cudaStreamCreateWithFlags(&c->sh->b_copy[i], cudaStreamNonBlocking));
                CK(cudaEventCreateWithFlags(&c->sh->b_ready[i], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&c->sh->b_done[i], cudaEventDisableTiming));
            }
        }
        return c.release();
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_split_open: %s\n", e.what());
        return nullptr;
    }
}

void* solo_split_open_sibling(void* h, int slot) {
    try {
        auto* base = (SplitCtx*)h;
        if (!base || !base->sh || base->sh->slots < 2 || slot <= 0 || slot >= base->sh->slots)
            throw std::runtime_error("sibling slot out of range");
        auto c = std::make_unique<SplitCtx>();
        c->sh = base->sh;
        c->slot = slot;
        c->a = base->a;
        c->b = base->b;
        c->sh->handles[slot] = c.get();
        c->seq_h = {HASH_A0, HASH_B0};
        {
            const char* sh = getenv("SOLO_SNAP_HASH");
            c->snap_hash = !(sh && atoi(sh) == 0);
            c->snap_debug = env_int("SOLO_SNAP_DEBUG", 0) != 0;
            c->snap_time = env_int("SOLO_SNAP_TIME", 0) != 0;
        }
        c->mtp = base->mtp;
        c->hc = base->hc;
        c->batch = base->batch;
        c->pipe = base->pipe;
        pipe_setup(c.get());
        {  // prompt snapshots for this sibling handle (same host-direct policy as the base in multi-slot mode)
            const char* se = getenv("SOLO_SPLIT_SNAP");
            const char* sn = getenv("SOLO_SPLIT_SNAP_N");
            int snap_slots = sn ? atoi(sn) : 8;
            if (snap_slots > 64) snap_slots = 64;
            c->snap_direct = true;
            c->snap_n = (!se || atoi(se) != 0) && snap_slots > 0 ? snap_slots : 0;
            if (c->snap_n > 0) {
                const size_t za = c->a->state_bytes(), zb = c->b->state_bytes();
                c->snap_pos.assign(c->snap_n, (size_t)-1);
                c->snap_a.assign(c->snap_n, nullptr);
                c->snap_b.assign(c->snap_n, nullptr);
                c->snap_a_host_ok.assign(c->snap_n, 0);
                c->snap_b_host_ok.assign(c->snap_n, 0);
                c->snap_h.assign(c->snap_n, Hash128{0, 0});
                c->snap_img.assign(c->snap_n, 0);
                c->snap_periodic.assign(c->snap_n, 0);
                c->snap_bad.assign(c->snap_n, 0);
                c->snap_ts.assign(c->snap_n, 0);
                c->snap_period_n = std::max(0, std::min(env_int("SOLO_SPLIT_SNAP_PERIOD_SLOTS", 0), c->snap_n - 1));
                c->snap_dedup = env_int("SOLO_SNAP_DEDUP", 1) != 0;
                c->snap_dedup_debug = env_int("SOLO_SNAP_DEDUP_DEBUG", 0) != 0;
                c->snap_host = true;  // host state is allocated lazily per live snapshot
                c->snap_buf_a.assign(c->snap_n, nullptr);
                c->snap_buf_b.assign(c->snap_n, nullptr);
            }
            if (c->snap_n > 0) {
                const bool streaming = c->a->kv_streaming() || c->b->kv_streaming();
                c->snap_kv = c->snap_hash && !streaming;
                if (c->snap_kv) {
                    c->kv_bits = (size_t)c->a->opt.max_ctx;
                    c->kv_token_a = c->a->kv_token_bytes();
                    c->kv_token_b = c->b->kv_token_bytes();
                    int mb = env_int("SOLO_SNAP_KV_MB", 512);
                    mb = std::max(64, mb / (c->sh->slots * 2));
                    c->kv_budget = (size_t)mb << 20;
                    c->kv_a.resize(c->snap_n);
                    c->kv_b.resize(c->snap_n);
                    c->kv_ok.reset(new std::atomic<uint8_t>[c->snap_n]);
                    for (int i = 0; i < c->snap_n; ++i) c->kv_ok[i].store(0, std::memory_order_relaxed);
                }
                fprintf(stderr, "solo_split: sibling %d prompt snapshots (%d periodic + %d end), state in %s\n",
                        c->snap_n, c->snap_period_n, c->snap_n - c->snap_period_n,
                        c->snap_host ? "pinned host RAM (direct)" : "VRAM");
            }
        }
        CK(cudaMallocHost(&c->pbuf[0], (size_t)c->batch * c->hc * 4));
        CK(cudaMallocHost(&c->pbuf[1], (size_t)c->batch * c->hc * 4));
        return c.release();
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_split_open_sibling: %s\n", e.what());
        return nullptr;
    }
}

void solo_split_request(void* h, const int* stop, int n_stop, int budget) {
    auto* c = (SplitCtx*)h;
    c->stop.assign(stop, stop + n_stop);
    c->budget = budget;
}

int solo_split_prefill(void* h, const int* toks, int n, float temp, int top_k, float top_p, float min_p,
                       unsigned long long seed, int* computed) {
    SharedGuard guard((SplitCtx*)h);
    auto* c = (SplitCtx*)h;
    struct SnapTimeReport {
        SplitCtx* c;
        explicit SnapTimeReport(SplitCtx* x) : c(x) {
            if (c && c->snap_time) {
                c->snap_before_s = c->snap_restore_s = c->snap_save_s = 0;
                c->snap_before_calls = c->snap_restore_calls = c->snap_save_calls = c->snap_rows = 0;
            }
        }
        ~SnapTimeReport() {
            if (c && c->snap_time)
                fprintf(stderr, "solo_snap: time before_write=%.3f ms restore=%.3f ms save=%.3f ms calls=%llu/%llu/%llu rows=%llu\\n",
                        c->snap_before_s * 1000.0, c->snap_restore_s * 1000.0, c->snap_save_s * 1000.0,
                        c->snap_before_calls, c->snap_restore_calls, c->snap_save_calls, c->snap_rows);
        }
    } snap_time_report(c);
    try {
        ensure_shared_kv(c, (size_t)n);
        c->sp.temp = temp;
        c->sp.top_k = top_k;
        c->sp.top_p = top_p;
        c->sp.min_p = min_p;
        c->seed = seed;
        c->stopped = false;
        c->q5_s = 6;
        c->q5_t = 10;
        pipe_rollback(c);  // A may be ahead of the committed sequence
        const size_t n_prompt = (size_t)n;
        if (n_prompt > 0) ++c->snap_requests;
        const size_t L = c->seq.size();
        const bool cur_has_img = !c->img_spans.empty();
        size_t k = 0;
        while (k < n_prompt && k < L && toks[k] == c->seq[k]) ++k;
        const bool token_seq_ok = (k == L);
        const bool hash_ok = c->snap_hash && (!cur_has_img || c->salt_valid);
        bool cur_hash_ok = false;
        int best_slot = -1;
        size_t best_pos = 0;
        uint64_t best_ts = 0;
        if (c->snap_debug) {
            fprintf(stderr, "solo_snap: req n=%zu L=%zu k=%zu token_seq_ok=%d has_img=%d spans=%zu salt=%d "
                            "seq=%016llx%016llx snap_n=%d hash_ok=%d snap_max=%zu\n",
                    n_prompt, L, k, (int)token_seq_ok, (int)cur_has_img, c->img_spans.size(), (int)c->salt_valid,
                    (unsigned long long)c->seq_h.a, (unsigned long long)c->seq_h.b, c->snap_n, (int)hash_ok, c->snap_max);
            for (const auto& s : c->img_spans)
                fprintf(stderr, "solo_snap: img span pos=%zu n=%zu\n", s.pos, s.n);
            for (int i = 0; i < c->snap_n; ++i) {
                const int kvok = c->snap_kv ? c->kv_ok[i].load(std::memory_order_relaxed) : 1;
                const size_t ba = c->snap_kv ? c->kv_a[i].bytes : 0;
                const size_t bb = c->snap_kv ? c->kv_b[i].bytes : 0;
                fprintf(stderr, "solo_snap: slot=%d pos=%lld img=%d per=%d kvok=%d bytes=%zu+%zu hash=%016llx%016llx\n",
                        i, (long long)c->snap_pos[i], (int)c->snap_img[i], (int)(i < c->snap_period_n ? 1 : 0), kvok, ba, bb,
                        (unsigned long long)c->snap_h[i].a, (unsigned long long)c->snap_h[i].b);
            }
        }
        if (hash_ok) {
            std::vector<size_t> cpos;
            std::vector<int> cslot;
            if (token_seq_ok) cpos.push_back(L);
            for (int i = 0; i < c->snap_n; ++i) {
                if (c->snap_pos[i] == (size_t)-1 || c->snap_pos[i] > n_prompt) continue;
                if (c->snap_kv && c->kv_ok[i].load(std::memory_order_relaxed) == 0) continue;
                cslot.push_back(i);
                cpos.push_back(c->snap_pos[i]);
            }
            if (!cpos.empty()) {
                std::sort(cpos.begin(), cpos.end());
                cpos.erase(std::unique(cpos.begin(), cpos.end()), cpos.end());
                std::vector<Hash128> hashes(cpos.size());
                Hash128 h = {HASH_A0, HASH_B0};
                size_t next = 0;
                const size_t maxp = cpos.back();
                for (size_t p = 0; p <= maxp; ++p) {
                    while (next < cpos.size() && cpos[next] == p) { hashes[next] = h; ++next; }
                    if (p == maxp) break;
                    hash_token(h, p, toks[p], c->img_spans, c->salt_valid, c->salt_hi, c->salt_lo);
                }
                auto h_at = [&](size_t pos) -> const Hash128& {
                    auto it = std::lower_bound(cpos.begin(), cpos.end(), pos);
                    return hashes[(size_t)(it - cpos.begin())];
                };
                if (token_seq_ok) {
                    const Hash128& hl = h_at(L);
                    cur_hash_ok = (hl.a == c->seq_h.a && hl.b == c->seq_h.b);
                    if (c->snap_debug)
                        fprintf(stderr, "solo_snap: seq hash at L=%zu is %016llx%016llx cur_hash_ok=%d\n", L,
                                (unsigned long long)hl.a, (unsigned long long)hl.b, (int)cur_hash_ok);
                }
                for (int i : cslot) {
                    const Hash128& hs = h_at(c->snap_pos[i]);
                    const bool match = hs.a == c->snap_h[i].a && hs.b == c->snap_h[i].b;
                    if (c->snap_debug)
                        fprintf(stderr, "solo_snap: slot=%d pos=%zu hash_match=%d (have %016llx%016llx)\n", i,
                                c->snap_pos[i], (int)match, (unsigned long long)hs.a, (unsigned long long)hs.b);
                    if (!match) continue;
                    if (best_slot < 0 || c->snap_pos[i] > best_pos ||
                        (c->snap_pos[i] == best_pos && c->snap_ts[i] > best_ts)) {
                        best_slot = i;
                        best_pos = c->snap_pos[i];
                        best_ts = c->snap_ts[i];
                    }
                }
            }
        }
        if (c->snap_debug)
            fprintf(stderr, "solo_snap: best_slot=%d best_pos=%zu best_ts=%llu\n", best_slot, best_pos,
                    (unsigned long long)best_ts);
        auto reset_seq = [&]() {
            c->a->activate();
            c->a->reset();
            c->b->activate();
            c->b->reset();
            if (c->mtp) c->b->mtp_reset();
            c->seq.clear();
            c->idx3.clear();
            c->indexed = 0;
            c->seq_h = {HASH_A0, HASH_B0};
            c->p2_acc = 0.5;  // a new conversation starts at depth 1 and ramps up from its own acceptance
        };
        bool snap_loaded = false;
        auto load_snap = [&](int slot) {
            snap_loaded = true;
            ++c->snap_snapshot_hits;
            if (slot < c->snap_period_n) ++c->snap_periodic_hits;
            const bool hot_a = c->snap_host && !c->snap_direct && c->snap_stage_valid_a && c->snap_stage_slot_a == slot;
            const bool hot_b = c->snap_host && !c->snap_direct && c->snap_stage_valid_b && c->snap_stage_slot_b == slot;
            int hot_a_r = -1;
            if (c->snap_direct)
                for (int r = 0; r < kHotA; ++r)
                    if (c->sh->a_stage[c->slot][r] && c->sh->a_hot_slot[c->slot][r] == slot) { hot_a_r = r; break; }
            const bool hot_a_multi = hot_a_r >= 0;
            int hot_b_r = -1;
            if (c->snap_direct)
                for (int r = 0; r < kHotB; ++r)
                    if (c->sh->b_stage[c->slot][r] && c->sh->b_hot_slot[c->slot][r] == slot) { hot_b_r = r; break; }
            const bool hot_b_multi = hot_b_r >= 0;
            if (c->snap_host && !c->snap_direct) {
                if (!hot_a) snap_sync_copy(c, true);
                if (!hot_b) snap_sync_copy(c, false);
            }
            c->a->activate();
            kv_restore(c, true, slot);
            if (hot_a) c->a->load_state_dev(c->snap_stage_a);
            else if (hot_a_multi) c->a->load_state_dev(c->sh->a_stage[c->slot][hot_a_r]);
            else {
                if (c->snap_direct && c->sh->a_used[c->slot]) c->a->wait_copy_done(c->sh->a_done[c->slot]);
                snap_restore_state(c, true, slot);
            }
            c->b->activate();
            kv_restore(c, false, slot);
            if (hot_b) c->b->load_state_dev(c->snap_stage_b);
            else if (hot_b_multi) c->b->load_state_dev(c->sh->b_stage[c->slot][hot_b_r]);
            else {
                if (c->snap_direct && c->sh->b_used[c->slot]) c->b->wait_copy_done(c->sh->b_done[c->slot]);
                snap_restore_state(c, false, slot);
            }
            if (c->snap_direct) {
                c->a->activate();
                c->a->sync_state_stream();
                c->b->activate();
                c->b->sync_state_stream();
            } else if (c->snap_host) {
                if (!hot_a) {
                    c->a->activate();
                    c->a->sync_state_stream();
                }
                if (!hot_b) {
                    c->b->activate();
                    c->b->sync_state_stream();
                }
            }
            // The snapshot may belong to another conversation: the prefix is the current prompt's, not the
            // previous c->seq's. PLE n-gram rows and future n-gram lookups read these tokens.
            c->seq.assign(toks, toks + c->snap_pos[slot]);
            c->a->set_history(c->seq.data(), (int)c->seq.size());
            c->idx3.clear();
            c->indexed = 0;
            c->seq_h = c->snap_h[slot];
        };
        if (!c->snap_hash) {
            if (k != L) {  // old positional fallback: newest snapshot at or before the common prefix
                size_t best = 0;
                int bs = -1;
                for (int i = 0; i < c->snap_n; ++i)
                    if (c->snap_pos[i] != (size_t)-1 && c->snap_pos[i] <= k && c->snap_pos[i] > best &&
                        !(c->snap_kv && c->kv_ok[i].load(std::memory_order_relaxed) == 0)) {
                        best = c->snap_pos[i];
                        bs = i;
                    }
                if (bs >= 0) { load_snap(bs); k = best; }
                else { reset_seq(); k = 0; }
            }
        } else if (!hash_ok) {
            // An image without identity cannot reuse a state, even if the placeholder tokens match.
            reset_seq();
            k = 0;
        } else if (token_seq_ok && cur_hash_ok) {
            if (best_slot >= 0 && best_pos > L) { load_snap(best_slot); k = best_pos; }
        } else if (best_slot >= 0) {
            load_snap(best_slot);
            k = best_pos;
        } else {
            reset_seq();
            k = 0;
        }
        if (!snap_loaded) {
            if (token_seq_ok && cur_hash_ok && k > 0) ++c->snap_seq_hits;
            else ++c->snap_misses;
        }
        c->snap_reused_tokens += (long long)k;
        if (c->snap_debug)
            fprintf(stderr, "solo_snap: chosen k=%zu n=%zu computed=%zu branch=%s%s\n", k, n_prompt,
                    n_prompt - k, token_seq_ok && cur_hash_ok ? "seq-extend" : (best_slot >= 0 ? "snapshot" : "reset"),
                    (!c->snap_hash || !hash_ok) ? " (hash-off)" : "");
        c->pos = (int)k;
        const int batch = c->batch;
        const int n0 = (int)k;
        const int* tk = toks + n0;
        const int tn = n - n0;
        struct PeriodSnap { int pos, slot; Hash128 hash; };
        std::vector<PeriodSnap> periods;
        static const int sub_n = env_int("SOLO_SPLIT_SUBCHUNK", 2);
        static const int sub_min = env_int("SOLO_SPLIT_SUBCHUNK_MIN", 256);
        // T >= 768 takes the MoE MBT=32 path (model.cu); splitting it loses those tiles.
        static const int sub_max = env_int("SOLO_SPLIT_SUBCHUNK_MAX", 767);
        const bool small_pipe = sub_n > 1 && tn > 0 && tn <= batch && tn >= sub_min && tn <= sub_max;
        // 1536..batch prompts run A/B over two >=768-token chunks, keeping the MBT=32 MoE tiles.
        static const int big_pipe_on = env_int("SOLO_SPLIT_BIGPIPE", 1);
        // 1024..1535: anchor the first chunk at 768 (MBT=32); 1536..batch: two equal >=768 chunks.
        const bool big_pipe = big_pipe_on && tn > sub_max && tn <= batch && tn >= 1024;
        // Balance mid-size multi-chunk prompts; keep the long-prompt chunking (and 33k outputs) unchanged.
        static const int balance_on = env_int("SOLO_SPLIT_BALANCE", 1);
        int chunk = batch;
        if (small_pipe) {
            chunk = (tn + sub_n - 1) / sub_n;
            if (chunk < 64) chunk = 64;
            if (chunk > batch) chunk = batch;
        } else if (big_pipe) {
            chunk = tn < 1536 ? 768 : (tn + 1) / 2;
        } else if (balance_on && tn > batch && tn <= 16384) {
            const int nch = (tn + batch - 1) / batch;
            chunk = (tn + nch - 1) / nch;
        }
        int done_tn = tn;  // pipeline cancellation may stop before tn
        if (tn <= 0) {
            // the prompt is already in the cards; the logits of the last processed token are the answer's input
        } else if (tn <= batch && !small_pipe && !big_pipe) {
            c->a->activate();
            kv_before_write(c, true, n0, tn);
            c->a->forward(tk, tn, n0, nullptr, false);
            c->b->activate();
            kv_before_write(c, false, n0, tn);
            c->b->forward_res(c->a->stage_res(), tn, n0, nullptr, false);
            if (c->mtp && getenv("SOLO_SPLIT_MTP")[0] != '2') c->b->mtp_catchup(tk, tn, n0);
        } else {
            static const int period_chunks = env_int("SOLO_SPLIT_SNAP_PERIOD", 4);
            const int num_chunks = (tn + chunk - 1) / chunk;
            if (tn > batch && c->snap_hash && c->snap_kv && c->snap_n > 1 && c->snap_period_n > 0 && period_chunks > 0 &&
                num_chunks > period_chunks) {
                int maxper = c->snap_period_n, stride = period_chunks;
                while ((num_chunks - 1) / stride > maxper) ++stride;
                size_t hp = (size_t)n0;
                Hash128 hh = c->seq_h;
                for (int ch = stride; ch < num_chunks; ch += stride) {
                    const size_t pos = (size_t)n0 + (size_t)ch * (size_t)chunk;
                    if (pos >= (size_t)n) break;
                    for (size_t q = hp; q < pos; ++q)
                        hash_token(hh, q, toks[q], c->img_spans, c->salt_valid, c->salt_hi, c->salt_lo);
                    hp = pos;
                    const int slot = c->snap_next_period++ % c->snap_period_n;
                    c->snap_pos[slot] = (size_t)-1;
                    snap_assign_buf(c, true, slot, nullptr);
                    snap_assign_buf(c, false, slot, nullptr);
                    c->kv_ok[slot].store(0, std::memory_order_relaxed);
                    c->kv_a[slot].drop();
                    c->kv_b[slot].drop();
                    periods.push_back({(int)pos, slot, hh});
                }
            }
            struct Item { int slot, pos, count; };
            std::mutex mu;
            std::condition_variable cv;
            std::deque<int> freeq = {0, 1};
            std::deque<Item> readyq;
            bool done = false;
            int processed_tn = 0;
            std::thread ta([&] {
                int p = 0;
                for (; p < tn;) {
                    if (c->cancel.load(std::memory_order_relaxed)) break;
                    const int m = std::min(chunk, tn - p);
                    int slot;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return !freeq.empty() || c->cancel.load(std::memory_order_relaxed); });
                        if (c->cancel.load(std::memory_order_relaxed)) break;
                        slot = freeq.front();
                        freeq.pop_front();
                    }
                    c->a->activate();
                    for (const auto& pr : periods)
                        if (pr.pos == n0 + p) snap_save(c, true, pr.slot, pr.hash);
                    kv_before_write(c, true, n0 + p, m);
                    c->a->forward(tk + p, m, n0 + p, nullptr, false);
                    memcpy(c->pbuf[slot], c->a->stage_res(), (size_t)m * c->hc * 4);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        readyq.push_back({slot, n0 + p, m});
                    }
                    cv.notify_all();
                    p += m;
                }
                processed_tn = p;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    done = true;
                }
                cv.notify_all();
            });
            for (;;) {
                Item it;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return !readyq.empty() || done; });
                    if (readyq.empty() && done) break;
                    it = readyq.front();
                    readyq.pop_front();
                }
                c->b->activate();
                kv_before_write(c, false, it.pos, it.count);
                c->b->forward_res(c->pbuf[it.slot], it.count, it.pos, nullptr, false);
                if (c->mtp && getenv("SOLO_SPLIT_MTP")[0] != '2') c->b->mtp_catchup(tk + (it.pos - n0), it.count, it.pos);
                for (const auto& pr : periods)
                    if (pr.pos == it.pos + it.count) snap_save(c, false, pr.slot, pr.hash);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    freeq.push_back(it.slot);
                }
                cv.notify_all();
            }
            ta.join();
            if (c->cancel.load(std::memory_order_relaxed) && processed_tn < tn) done_tn = processed_tn;
        }
        const int done_n = n0 + done_tn;
        for (int p = n0; p < done_n; ++p)
            hash_token(c->seq_h, (size_t)p, toks[p], c->img_spans, c->salt_valid, c->salt_hi, c->salt_lo);
        c->seq.insert(c->seq.end(), toks + n0, toks + done_n);
        c->pos = done_n;
        kv_prune_dead(c);
        for (const auto& pr : periods) {
            if (pr.pos >= done_n) continue;
            const int slot = pr.slot;
            if (slot >= 0 && slot < (int)c->snap_bad.size() && c->snap_bad[slot]) {
                c->snap_pos[slot] = (size_t)-1;
                c->snap_h[slot] = Hash128{0, 0};
                c->snap_periodic[slot] = 0;
                c->snap_ts[slot] = 0;
                if (c->snap_kv && c->kv_ok) {
                    c->kv_a[slot].drop();
                    c->kv_b[slot].drop();
                    c->kv_ok[slot].store(0, std::memory_order_relaxed);
                }
                continue;
            }
            c->snap_pos[slot] = (size_t)pr.pos;
            c->snap_h[slot] = pr.hash;
            c->snap_img[slot] = cur_has_img ? 1 : 0;
            c->snap_periodic[slot] = 1;
            c->snap_ts[slot] = ++c->snap_clock;
            kv_save_snapshot(c, slot, (size_t)pr.pos);
        }
        if (c->snap_n > 0) {  // the end of a prompt is where the next prompt most likely shares its prefix
            int dup = -1;
            for (int i = 0; i < c->snap_n; ++i)
                if (c->snap_pos[i] == (size_t)done_n && c->snap_h[i].a == c->seq_h.a && c->snap_h[i].b == c->seq_h.b &&
                    c->snap_img[i] == (cur_has_img ? 1 : 0) &&
                    (!c->snap_kv || c->kv_ok[i].load(std::memory_order_relaxed)))
                    dup = i;
            if (dup >= 0) {
                c->snap_ts[dup] = ++c->snap_clock;  // touch: the state is already in the hot stages / host
            } else {
                const int end_slots = c->snap_n - c->snap_period_n;
                const int slot = c->snap_period_n + (c->snap_next_end++ % end_slots);
                c->snap_pos[slot] = (size_t)done_n;
                c->snap_h[slot] = c->seq_h;
                c->snap_img[slot] = cur_has_img ? 1 : 0;
                c->snap_periodic[slot] = 0;
                c->snap_ts[slot] = ++c->snap_clock;
                kv_save_snapshot(c, slot, (size_t)done_n);
                c->a->activate();
                snap_save(c, true, slot, c->seq_h);
                c->b->activate();
                snap_save(c, false, slot, c->seq_h);
            }
        }
        if (c->snap_dedup_debug) {
            const auto& st = c->sh->snap_stats;
            fprintf(stderr, "solo_snap_dedup: req worker=%d saves=%llu hits=%llu misses=%llu dups=%llu mat=%llu merges=%llu allocs=%llu fails=%llu live=%.1fMB pool=%zu\n",
                    c->slot, st.saves.load(), st.save_hits.load(), st.save_misses.load(), st.hash_dups.load(),
                    st.materialize.load(), st.materialize_merges.load(), st.allocs.load(), st.alloc_fails.load(),
                    st.bytes_live.load() / 1048576.0, (unsigned long long)st.live.load());
        }
        c->img_spans.clear();
        if (done_tn < tn) {
            if (computed) *computed = done_tn;
            return -3;
        }
        c->b->activate();
        c->b->sample(1, c->sp, c->seed, &c->last, nullptr);
        if (computed) *computed = done_tn;
        return c->last;
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_split_prefill: %s\n", e.what());
        return -1;
    }
}

// B verifies a 1-2 token chain while A prepares the next one. The chain includes the pending token (last) plus
// an optional draft; a failed next chain is rolled back to a D2D snapshot of the committed position.
static int pipe2_step(SplitCtx* c, int* out, int cap) {
    const int pos = c->pos;
    const bool dbg = getenv("SOLO_DBG_PIPE") && atoi(getenv("SOLO_DBG_PIPE"));
    const double t_start = now_s();
    if (c->chain_n <= 0) {
        if (!c->p2_before) c->p2_before = c->astate;
        c->a->activate();
        c->a->save_state_dev(c->p2_before);  // state at the committed position
        int nt[8] = {c->last, -1, -1, -1, -1, -1, -1, -1};
        const int want = pipe2_want_depth(c);
        int nl = 1;
        if (want > 1) {
            std::vector<int> dd;
            c->lookup_draft_v(&nt[0], 1, want - 1, dd);
            nl = std::min(want, 1 + (int)dd.size());
            for (int k = 1; k < nl; ++k) nt[k] = dd[k - 1];
        }
        c->a->activate();
        kv_before_write(c, true, pos, nl);
        pipe2_a_forward(c, nt, nl, pos, false);
        memcpy(c->rbuf, c->a->stage_res(), (size_t)nl * c->hc * 4);
        c->chain_n = nl;
        c->chain_tok[0] = nt[0];
        c->chain_tok[1] = nt[1];
        c->chain_tok[2] = nt[2];
        c->chain_tok[3] = nt[3];
        c->chain_tok[4] = nt[4];
        c->chain_tok[5] = nt[5];
        c->chain_tok[6] = nt[6];
        c->chain_tok[7] = nt[7];
    }
    const int L = c->chain_n;
    uint8_t* snap_after = (c->p2_before == c->astate) ? c->astate2 : c->astate;
    c->a->activate();
    c->a->save_state_dev(snap_after);  // state after the ready chain
    const int want = pipe2_want_depth(c);
    const int gmax = std::min(want, std::min(c->p2_depth, L + 1));
    std::vector<int> gd;
    if (gmax > 0) c->lookup_draft_v(c->chain_tok, L, gmax, gd);
    int g[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int gn = std::min(gmax, (int)gd.size());
    for (int k = 0; k < gn; ++k) g[k] = gd[k];
    bool aok = true;
    std::thread tw;
    if (gn > 0) {
        c->spec_try++;
        c->n_drafted++;
        tw = std::thread([c, g, gn, pos, L, &aok]() {
            try {
                c->a->activate();
                kv_before_write(c, true, pos + L, gn);
                pipe2_a_forward(c, g, gn, pos + L, true);
            } catch (...) {
                aok = false;
            }
        });
    }
    c->b->activate();
    kv_before_write(c, false, pos, L);
    c->b->forward_res(c->rbuf, L, pos, nullptr, L > 1, L > 1, true);
    int s[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    c->b->sample(L, c->sp, c->seed + pos, s, nullptr);
    int i = 0;
    while (i < L - 1 && s[i] == c->chain_tok[i + 1]) ++i;
    const int raw_i = i;
    for (int k = 0; k < i; ++k)
        if (std::find(c->stop.begin(), c->stop.end(), c->chain_tok[k + 1]) != c->stop.end()) { i = k; break; }
    i = std::min(i, cap - 1);
    if (c->budget > 0) {
        const int max_i = std::max(0, (int)c->budget - 1);
        if (i > max_i) i = max_i;
        c->budget -= i + 1;
    }
    const int n = i + 1;
    const int m = i + 1;
    if (L > 1) {
        c->b->activate();
        c->b->commit(n);
    }
    if (tw.joinable()) tw.join();
    const bool guess_hit = gn > 0 && aok && n == L && s[L - 1] == g[0];
    if (L >= 2) c->p2_acc = 0.8 * c->p2_acc + 0.2 * (raw_i >= 1 ? 1.0 : 0.0);
    else if (gn > 0) c->p2_acc = 0.8 * c->p2_acc + 0.2 * (s[0] == g[0] ? 1.0 : 0.0);
    c->p2_steps++;
    c->p2_draft += (L - 1) + (gn > 0 ? 1 : 0);
    c->p2_accept += raw_i + (guess_hit ? 1 : 0);
    c->n_drafted += (L - 1) + (gn > 0 ? 1 : 0);
    c->n_accepted += raw_i + (guess_hit ? 1 : 0);
    const int new_pos = pos + n;
    const int new_pending = s[i];
    for (int k = 0; k < i; ++k) out[k] = c->chain_tok[k + 1];
    out[i] = s[i];
    for (int k = 0; k < n; ++k) {
        hash_event(c->seq_h, 1, (uint32_t)c->chain_tok[k]);
        c->seq.push_back(c->chain_tok[k]);
    }
    c->pos = new_pos;
    c->last = new_pending;
    if (guess_hit) {
        c->a->activate();
        memcpy(c->rbuf, c->a->stage_res(), (size_t)gn * c->hc * 4);
        c->chain_n = gn;
        c->chain_tok[0] = g[0];
        c->chain_tok[1] = gn > 1 ? g[1] : -1;
        c->chain_tok[2] = gn > 2 ? g[2] : -1;
        c->chain_tok[3] = gn > 3 ? g[3] : -1;
        c->chain_tok[4] = gn > 4 ? g[4] : -1;
        c->chain_tok[5] = gn > 5 ? g[5] : -1;
        c->chain_tok[6] = gn > 6 ? g[6] : -1;
        c->chain_tok[7] = gn > 7 ? g[7] : -1;
        c->p2_before = snap_after;
    } else {
        if (n == L) {
            c->a->activate();
            c->a->load_state_dev(snap_after);
            c->p2_before = snap_after;
        } else {
            c->a->activate();
            c->a->load_state_dev(c->p2_before);
            kv_before_write(c, true, pos, n);
            pipe2_a_forward(c, c->chain_tok, n, pos, false);
            c->a->save_state_dev(c->p2_before);  // now the state at new_pos
        }
        int nt[8] = {new_pending, -1, -1, -1, -1, -1, -1, -1};
        const int want2 = pipe2_want_depth(c);
        int nl = 1;
        if (want2 > 1) {
            std::vector<int> dd;
            c->lookup_draft_v(&new_pending, 1, want2 - 1, dd);
            nl = std::min(want2, 1 + (int)dd.size());
            for (int k = 1; k < nl; ++k) nt[k] = dd[k - 1];
        }
        c->a->activate();
        kv_before_write(c, true, new_pos, nl);
        pipe2_a_forward(c, nt, nl, new_pos, false);
        memcpy(c->rbuf, c->a->stage_res(), (size_t)nl * c->hc * 4);
        c->chain_n = nl;
        c->chain_tok[0] = nt[0];
        c->chain_tok[1] = nt[1];
        c->chain_tok[2] = nt[2];
        c->chain_tok[3] = nt[3];
        c->chain_tok[4] = nt[4];
        c->chain_tok[5] = nt[5];
        c->chain_tok[6] = nt[6];
        c->chain_tok[7] = nt[7];
    }
    if (std::find(c->stop.begin(), c->stop.end(), s[i]) != c->stop.end()) c->stopped = true;
    c->n_steps++;
    c->n_emitted += m;
    if (dbg)
        fprintf(stderr, "pipe2 %s L=%d i=%d n=%d gn=%d acc=%.2f t=%.2f ms\n", guess_hit ? "HIT " : "MISS", L, i, n,
                gn, c->p2_acc, (now_s() - t_start) * 1e3);
    return m;
}

int solo_split_step(void* h, int* out, int cap) {
    SharedGuard guard((SplitCtx*)h);
    auto* c = (SplitCtx*)h;
    try {
        if (c->stopped || cap < 1) return 0;
        if (c->budget == 0) { c->stopped = true; return 0; }
        ensure_shared_kv(c, (size_t)c->pos + 17);
        static const int pipe_min = env_int("SOLO_SPLIT_PIPE_MIN", 256);
        if (c->pipe && c->draft && (int)c->seq.size() >= pipe_min) {
            if (c->pipe2) return pipe2_step(c, out, cap);
            const int pos = c->pos, last = c->last;
            static const bool dbg = getenv("SOLO_DBG_PIPE") && atoi(getenv("SOLO_DBG_PIPE"));
            const double dq0 = now_s();
            bool hit = false;
            if (c->a_spec) {
                if (c->a_spec_tok == last) {
                    hit = true;
                    c->spec_hit++;
                    c->n_accepted++;
                } else {
                    c->a->activate();
                    c->a->load_state_dev(c->astate);
                    c->a_spec = false;
                }
            }
            if (hit) {
                // c->rbuf already holds A's speculative residual saved at the end of the previous step
                c->a_spec = false;
            } else {
                c->a->activate();
                kv_before_write(c, true, pos, 1);
                c->a->forward(&last, 1, pos, nullptr, false, false, true);
                memcpy(c->rbuf, c->a->stage_res(), (size_t)c->hc * 4);
            }
            const double dq1 = now_s();
            // snapshot A, guess token pos+1 from the n-gram index, run A for it while B runs token pos
            c->a->activate();
            c->a->save_state_dev(c->astate);
            std::vector<int> dd;
            c->lookup_draft(last, 1, dd);
            if (dd.empty()) {
                // a wrong guess costs only the rollback (its forward runs in A's idle time while B has the token):
                // fall back to the latest earlier occurrence of the last two tokens
                const int n = (int)c->seq.size();
                if (n >= 2) {
                    for (int i = n - 1; i >= 1 && i >= n - 8192; --i)
                        if (c->seq[i - 1] == c->seq[n - 1] && c->seq[i] == last && i + 1 < n) {
                            dd.push_back(c->seq[i + 1]);
                            break;
                        }
                    if (dd.empty())  // last resort: the follower of the last occurrence of the same token
                        for (int i = n - 2; i >= 0 && i >= n - 8192; --i)
                            if (c->seq[i] == last) {
                                dd.push_back(c->seq[i + 1]);
                                break;
                            }
                }
            }
            const int d = dd.empty() ? -1 : dd[0];
            std::thread tw;
            bool ok = true;
            if (d >= 0) {
                c->spec_try++;
                c->n_drafted++;
                c->a_spec = true;
                c->a_spec_tok = d;
                tw = std::thread([c, d, pos, &ok]() {
                    try {
                        c->a->activate();
                        kv_before_write(c, true, pos + 1, 1);
                        c->a->forward(&d, 1, pos + 1, nullptr, false, false, true);
                    } catch (...) {
                        ok = false;
                    }
                });
            } else {
                c->a_spec = false;
                c->a_spec_tok = -1;
            }
            const double dq2 = now_s();
            c->b->activate();
            kv_before_write(c, false, pos, 1);
            c->b->forward_res(c->rbuf, 1, pos, nullptr, false, false, true);
            const double dq3 = now_s();
            int s = -1;
            c->b->sample(1, c->sp, c->seed + c->pos, &s, nullptr);
            const double dq4 = now_s();
            // Prefetch the PLE rows of the token just sampled: they are needed by the next step's A forward
            // when the speculative guess missed, and this overlaps any remaining speculative A work.
            static const bool ple_prefetch = env_int("SOLO_PLE_PREFETCH", 0) != 0;
            if (ple_prefetch) {
                const int ngram = c->a->hp.ple_ngram;
                if (ngram > 0 && ngram <= 8) {
                    int ctx[8];
                    const int target = pos + 1;
                    for (int j = 0; j < ngram; ++j) {
                        const int q = target - (ngram - 1) + j;
                        int t = -1;
                        if (q < 0) t = -1;
                        else if (q == target) t = s;
                        else if (q == pos) t = last;
                        else if (q < (int)c->seq.size()) t = c->seq[q];
                        ctx[j] = t;
                    }
                    c->a->prefetch_rows(ctx, ngram - 1, 1);
                }
            }
            if (tw.joinable()) tw.join();
            if (c->a_spec && ok) {
                c->a->activate();
                memcpy(c->rbuf, c->a->stage_res(), (size_t)c->hc * 4);
            }
            const double dq5 = now_s();
            if (dbg)
                fprintf(stderr, "pipe %s a=%.2f prep=%.2f b=%.2f samp=%.2f join=%.2f ms\n", hit ? "HIT " : "MISS",
                        (dq1 - dq0) * 1e3, (dq2 - dq1) * 1e3, (dq3 - dq2) * 1e3, (dq4 - dq3) * 1e3, (dq5 - dq4) * 1e3);
            if (!ok) c->a_spec = false;
            hash_event(c->seq_h, 1, (uint32_t)last);
            c->seq.push_back(last);
            c->pos++;
            c->last = s;
            if (c->budget > 0) --c->budget;
            c->n_steps++;
            c->n_emitted++;
            out[0] = s;
            if (std::find(c->stop.begin(), c->stop.end(), s) != c->stop.end()) c->stopped = true;
            return 1;
        }
        std::vector<int> d;
        bool from_lookup = false;
        static const bool lookup_on = !(getenv("SOLO_SPLIT_LOOKUP") && atoi(getenv("SOLO_SPLIT_LOOKUP")) == 0);
        if (c->draft) {
            const int avail = lookup_on ? c->lookup_draft(c->last, std::min(c->lookup_max, cap - 1), d) : 0;
            if (avail > 0) {
                d.resize(c->best_len(avail, c->acc_s / std::max(c->acc_t, 1e-9)));
                from_lookup = !d.empty();
            }
            if (d.empty() && c->mtp) {
                if (c->b->draft_head_is_q5()) {
                    const double acc = c->q5_s / std::max(c->q5_t, 1e-9);
                    c->b->set_draft_head(acc >= 0.80);
                }
                const int kmax = std::min(c->mtp_max,
                                          std::max(1, c->best_len(c->mtp_max, c->macc_s / std::max(c->macc_t, 1e-9))));
                SampleParams greedy;
                int prev = c->last;
                c->b->activate();
                for (int k = 0; k < kmax; ++k) {
                    c->b->mtp_draft(prev, c->pos + k, k);
                    int t;
                    float p;
                    c->b->sample(1, greedy, 0, &t, &p);
                    if (k > 0 && p < c->mtp_gate) break;
                    d.push_back(t);
                    prev = t;
                    if (p < c->mtp_gate) break;
                }
            }
        }
        const int K = (int)d.size();
        const int pos0 = c->pos;
        const double tv0 = now_s();
        int in[17];
        in[0] = c->last;
        for (int k = 0; k < K; ++k) in[1 + k] = d[k];
        // last + the drafts go through both stages in one batch; deferred: the recurrent state moves on
        // only by commit(n) below, the K/V rows written past the accepted prefix are overwritten next step
        c->a->activate();
        kv_before_write(c, true, c->pos, 1 + K);
        c->a->forward(in, 1 + K, c->pos, nullptr, false, K > 0);
        c->b->activate();
        kv_before_write(c, false, c->pos, 1 + K);
        c->b->forward_res(c->a->stage_res(), 1 + K, c->pos, nullptr, K > 0, K > 0);
        int s[17];
        c->b->sample(1 + K, c->sp, c->seed + c->pos, s, nullptr);
        int i = 0;
        while (i < K && s[i] == d[i]) ++i;
        for (int k = 0; k < i; ++k)
            if (std::find(c->stop.begin(), c->stop.end(), d[k]) != c->stop.end()) { i = k; break; }
        if (c->budget > 0) {
            i = std::min(i, std::max(0, (int)c->budget - 1));
            c->budget -= i + 1;
        }
        const int n = i + 1;  // tokens consumed: last_ and the accepted drafts
        if (K > 0) {
            c->a->activate();
            c->a->commit(n);
            c->b->activate();
            c->b->commit(n);
        }
        if (c->mtp) {
            c->b->activate();
            c->b->mtp_catchup(in, n, pos0);
        }
        for (int k = 0; k < n; ++k) { hash_event(c->seq_h, 1, (uint32_t)in[k]); c->seq.push_back(in[k]); }
        c->pos += n;
        int m = 0;
        for (int k = 0; k < i; ++k) out[m++] = d[k];
        out[m++] = s[i];
        c->last = s[i];
        c->n_steps++;
        c->n_drafted += K;
        c->n_accepted += i;
        c->n_emitted += m;
        const double tv = (now_s() - tv0) * 1e3;
        if (K > 0) {
            double& s_ = from_lookup ? c->acc_s : c->macc_s;
            double& t_ = from_lookup ? c->acc_t : c->macc_t;
            s_ = s_ * 0.97 + i;
            t_ = t_ * 0.97 + i + (i < K ? 1 : 0);
            if (!from_lookup) {
                c->q5_s = c->q5_s * 0.97 + i;
                c->q5_t = c->q5_t * 0.97 + i + (i < K ? 1 : 0);
            }
            static const bool online = getenv("SOLO_COST_ONLINE") && atoi(getenv("SOLO_COST_ONLINE"));  // as gen.cpp
            if (online) c->cost[1 + K] = 0.9 * c->cost[1 + K] + 0.1 * tv;
        }
        // Hand the end-of-generation token back so the server can classify it (finish "stop" or
        // "mark"); swallowing it makes every natural end of turn look like a length cut.
        if (std::find(c->stop.begin(), c->stop.end(), s[i]) != c->stop.end()) c->stopped = true;
        return m;
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_split_step: %s\n", e.what());
        return -2;
    }
}

int solo_split_force(void* h, int tok) {
    SharedGuard guard((SplitCtx*)h);
    auto* c = (SplitCtx*)h;
    try {
        pipe_rollback(c);
        c->a->activate();
        kv_before_write(c, true, c->pos, 1);
        c->a->forward(&tok, 1, c->pos, nullptr, false);
        c->b->activate();
        kv_before_write(c, false, c->pos, 1);
        c->b->forward_res(c->a->stage_res(), 1, c->pos, nullptr, false);
        if (c->mtp) c->b->mtp_catchup(&tok, 1, c->pos);
        hash_event(c->seq_h, 1, (uint32_t)tok);
        c->seq.push_back(tok);
        ++c->pos;
        c->b->activate();
        c->b->sample(1, c->sp, c->seed + c->pos, &c->last, nullptr);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_split_force: %s\n", e.what());
        return -1;
    }
}

void solo_split_draft(void* h, int on) { ((SplitCtx*)h)->draft = on != 0; }
void solo_split_cancel(void* h, int on) { ((SplitCtx*)h)->cancel.store(on != 0, std::memory_order_relaxed); }

// [steps, drafted, accepted, emitted] since open, same layout as solo_stats
void solo_split_draft_stats(void* h, long* s) {
    auto* c = (SplitCtx*)h;
    s[0] = c->n_steps;
    s[1] = c->n_drafted;
    s[2] = c->n_accepted;
    s[3] = c->n_emitted;
}

// [requests, seq_hits, snapshot_hits, periodic_hits, misses, evictions, periodic_evictions, end_evictions, reused_tokens]
void solo_split_snap_stats(void* h, long* s) {
    auto* c = (SplitCtx*)h;
    s[0] = (long)c->snap_requests; s[1] = (long)c->snap_seq_hits; s[2] = (long)c->snap_snapshot_hits;
    s[3] = (long)c->snap_periodic_hits; s[4] = (long)c->snap_misses; s[5] = (long)c->snap_evictions;
    s[6] = (long)c->snap_periodic_evictions; s[7] = (long)c->snap_end_evictions;
    s[8] = (long)c->snap_reused_tokens;
}

// Covers every worker sharing this handle's model: snapshots deduplication and lazy host-state pool.
void solo_split_snap_dedup_stats(void* h, long* s) {
    auto* c = (SplitCtx*)h;
    const auto& st = c->sh->snap_stats;
    s[0] = (long)st.saves.load();
    s[1] = (long)st.save_hits.load();
    s[2] = (long)st.save_misses.load();
    s[3] = (long)st.hash_dups.load();
    s[4] = (long)st.materialize.load();
    s[5] = (long)st.materialize_merges.load();
    s[6] = (long)st.allocs.load();
    s[7] = (long)st.alloc_fails.load();
    s[8] = (long)st.frees.load();
    s[9] = (long)st.bytes_live.load();
    s[10] = (long)st.bytes_alloc_total.load();
    s[11] = (long)st.bytes_free_total.load();
    s[12] = (long)st.live.load();
}

void solo_split_reset(void* h) {
    SharedGuard guard((SplitCtx*)h);
    auto* c = (SplitCtx*)h;
    c->a->activate();
    c->a->reset();
    c->b->activate();
    c->b->reset();
    if (c->mtp) c->b->mtp_reset();
    c->a_spec = false;
    c->chain_n = 0;
    c->p2_before = c->astate;
    c->p2_acc = 0.5;
    c->pos = 0;
    c->stopped = false;
    c->last = -1;
    c->seq.clear();
    c->idx3.clear();
    c->indexed = 0;
    c->seq_h = {HASH_A0, HASH_B0};
    c->img_spans.clear();
    c->salt_valid = false;
    c->salt_hi = c->salt_lo = 0;
    for (size_t& p : c->snap_pos) p = (size_t)-1;
    if (c->snap_direct) {
        for (int i = 0; i < c->snap_n; ++i) {
            snap_assign_buf(c, true, i, nullptr);
            snap_assign_buf(c, false, i, nullptr);
        }
        snap_pool_prune(c);
    }
    if (c->snap_kv) {
        for (int i = 0; i < c->snap_n; ++i) {
            c->kv_a[i].drop();
            c->kv_b[i].drop();
            c->kv_ok[i].store(0, std::memory_order_relaxed);
        }
    }
    c->snap_clock = 0;
    c->snap_next_period = 0;
    c->snap_next_end = 0;
    c->snap_max = 0;
    for (uint8_t& b : c->snap_bad) b = 0;
    if (c->sh->slots > 1) {
        for (int r = 0; r < kHotB; ++r) release_b_stage(c, c->slot, r, false);
        for (int r = 0; r < kHotA; ++r) release_a_stage(c, c->slot, r, false);
        c->a->release_kv_slot(c->slot);
        c->b->release_kv_slot(c->slot);
    }
}

int solo_split_pos(void* h) { return ((SplitCtx*)h)->pos; }
int solo_split_ctx(void* h) { return ((SplitCtx*)h)->a->opt.max_ctx; }
int solo_split_batch(void* h) { return ((SplitCtx*)h)->a->opt.max_batch; }

void solo_split_close(void* h) {
    auto* c = (SplitCtx*)h;
    std::lock_guard<std::mutex> lk(c->sh->mu);
    auto sh = c->sh;
    if (sh->handles[c->slot] == c) sh->handles[c->slot] = nullptr;
    bool last_handle = true;
    for (int i = 0; i < sh->slots; ++i) if (sh->handles[i]) last_handle = false;
    for (int r = 0; r < kHotB; ++r) release_b_stage(c, c->slot, r, false);
    for (int r = 0; r < kHotA; ++r) release_a_stage(c, c->slot, r, false);
    if (last_handle) {
        for (int i = 0; i < 2; ++i) {
            for (int r = 0; r < kHotB; ++r)
                if (sh->b_stage[i][r]) release_b_stage(c, i, r, false);
            for (int r = 0; r < kHotA; ++r)
                if (sh->a_stage[i][r]) release_a_stage(c, i, r, false);
        }
        for (int i = 0; i < 2; ++i) {
            if (sh->b_copy[i]) {
                cudaStreamSynchronize(sh->b_copy[i]);
                cudaStreamDestroy(sh->b_copy[i]);
                cudaEventDestroy(sh->b_ready[i]);
                cudaEventDestroy(sh->b_done[i]);
                sh->b_copy[i] = nullptr;
                sh->b_ready[i] = sh->b_done[i] = nullptr;
            }
            if (sh->a_copy[i]) {
                cudaStreamSynchronize(sh->a_copy[i]);
                cudaStreamDestroy(sh->a_copy[i]);
                cudaEventDestroy(sh->a_ready[i]);
                cudaEventDestroy(sh->a_done[i]);
                sh->a_copy[i] = nullptr;
                sh->a_ready[i] = sh->a_done[i] = nullptr;
            }
        }
    } else {
        if (sh->b_copy[c->slot]) {
            cudaStreamSynchronize(sh->b_copy[c->slot]);
            cudaStreamDestroy(sh->b_copy[c->slot]);
            cudaEventDestroy(sh->b_ready[c->slot]);
            cudaEventDestroy(sh->b_done[c->slot]);
            sh->b_copy[c->slot] = nullptr;
            sh->b_ready[c->slot] = sh->b_done[c->slot] = nullptr;
        }
        if (sh->a_copy[c->slot]) {
            cudaStreamSynchronize(sh->a_copy[c->slot]);
            cudaStreamDestroy(sh->a_copy[c->slot]);
            cudaEventDestroy(sh->a_ready[c->slot]);
            cudaEventDestroy(sh->a_done[c->slot]);
            sh->a_copy[c->slot] = nullptr;
            sh->a_ready[c->slot] = sh->a_done[c->slot] = nullptr;
        }
    }
    if (sh->slots > 1) {
        c->a->activate();
        c->a->select_slot(c->slot);
        c->a->sync_state_stream();
        c->a->release_kv_slot(c->slot);
        c->b->activate();
        c->b->select_slot(c->slot);
        c->b->sync_state_stream();
        c->b->release_kv_slot(c->slot);
        cudaDeviceSynchronize();
    }
    if (c->astate) {
        c->a->activate();
        c->a->sync_state_stream();
        cudaDeviceSynchronize();
        cudaFree(c->astate);
        c->astate = nullptr;
    }
    if (c->astate2) {
        c->a->activate();
        cudaDeviceSynchronize();
        cudaFree(c->astate2);
        c->astate2 = nullptr;
    }
    if (c->rbuf) { cudaFreeHost(c->rbuf); c->rbuf = nullptr; }
    if (c->pbuf[0]) cudaFreeHost(c->pbuf[0]);
    if (c->pbuf[1]) cudaFreeHost(c->pbuf[1]);
    if (c->snap_direct) {
        if (c->snap_host_a) cudaFreeHost(c->snap_host_a);
        if (c->snap_host_b) cudaFreeHost(c->snap_host_b);
    } else if (c->snap_host) {
        c->a->activate();
        if (c->snap_copy_a) cudaStreamSynchronize(c->snap_copy_a);
        c->b->activate();
        if (c->snap_copy_b) cudaStreamSynchronize(c->snap_copy_b);
        c->a->activate();
        if (c->snap_copy_a) cudaStreamDestroy(c->snap_copy_a);
        if (c->snap_ready_a) cudaEventDestroy(c->snap_ready_a);
        if (c->snap_done_a) cudaEventDestroy(c->snap_done_a);
        if (c->snap_stage_a) cudaFree(c->snap_stage_a);
        if (c->snap_host_a) cudaFreeHost(c->snap_host_a);
        c->b->activate();
        if (c->snap_copy_b) cudaStreamDestroy(c->snap_copy_b);
        if (c->snap_ready_b) cudaEventDestroy(c->snap_ready_b);
        if (c->snap_done_b) cudaEventDestroy(c->snap_done_b);
        if (c->snap_stage_b) cudaFree(c->snap_stage_b);
        if (c->snap_host_b) cudaFreeHost(c->snap_host_b);
    } else {
        c->a->activate();
        for (uint8_t* p : c->snap_a) if (p) cudaFree(p);
        c->b->activate();
        for (uint8_t* p : c->snap_b) if (p) cudaFree(p);
    }
    delete c;
}


// ---- vision: the mmproj runs on card 0 (the first stage, which also embeds), the rows go to its x0

int solo_split_vision_open(void* h, const char* mmproj) {
    SharedGuard guard((SplitCtx*)h);
    auto* c = (SplitCtx*)h;
    try {
        if (!c->sh->vis) c->sh->vis.reset(new Vision(mmproj, 0));
        // warm-up: runs every kernel once on a small grey image, so a broken projector fails at startup and the
        // first real request does not pay the module load
        {
            const int nx = 256, ny = 256;
            const int n_tok = c->sh->vis->n_tokens(nx, ny);
            std::vector<float> planar((size_t)3 * nx * ny, 0.f);  // (0.5 - 0.5) / 0.5 = 0
            std::vector<float> rows((size_t)n_tok * c->sh->vis->n_embd());
            const double t0 = now_s();
            c->sh->vis->encode(planar.data(), nx, ny, rows.data());
            double mn = 1e30, mx = -1e30;
            for (float v : rows) { if (v < mn) mn = v; if (v > mx) mx = v; }
            fprintf(stderr, "solo: vision warm-up %dx%d -> %d rows in %.0f ms (%.3f..%.3f)\n", nx, ny, n_tok,
                    (now_s() - t0) * 1e3, mn, mx);
        }
        c->a->activate();
        return c->sh->vis->n_embd();
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_split_vision_open: %s\n", e.what());
        return -1;
    }
}

int solo_split_vision_tokens(void* h, int nx, int ny) {
    SharedGuard guard((SplitCtx*)h);
    auto* c = (SplitCtx*)h;
    return c->sh->vis ? c->sh->vis->n_tokens(nx, ny) : -1;
}

int solo_split_vision_encode(void* h, const float* planar, int nx, int ny, float* rows) {
    SharedGuard guard((SplitCtx*)h);
    auto* c = (SplitCtx*)h;
    if (!c->sh->vis) return -1;
    try {
        c->sh->vis->encode(planar, nx, ny, rows);
        c->a->activate();
        return c->sh->vis->n_tokens(nx, ny);
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_split_vision_encode: %s\n", e.what());
        return -1;
    }
}

void solo_split_set_image(void* h, int pos0, int n_tok, const float* rows) {
    SharedGuard guard((SplitCtx*)h);
    auto* c = (SplitCtx*)h;
    c->a->activate();
    c->a->set_image(pos0, n_tok, rows);
    if (pos0 >= 0 && n_tok > 0) {
        // Replace a span at the same position so repeated set_image calls cannot duplicate it.
        for (auto& s : c->img_spans)
            if (s.pos == (size_t)pos0) { s.n = (size_t)n_tok; return; }
        c->img_spans.push_back({(size_t)pos0, (size_t)n_tok});
    }
}

void solo_split_clear_image(void* h) {
    SharedGuard guard((SplitCtx*)h);
    auto* c = (SplitCtx*)h;
    c->a->activate();
    c->a->clear_image();
    c->img_spans.clear();
}

void solo_split_set_salt(void* h, unsigned long long hi, unsigned long long lo) {
    auto* c = (SplitCtx*)h;
    c->salt_hi = hi;
    c->salt_lo = lo;
    c->salt_valid = true;
}

void solo_split_clear_salt(void* h) {
    auto* c = (SplitCtx*)h;
    c->salt_hi = c->salt_lo = 0;
    c->salt_valid = false;
}

}  // extern "C"