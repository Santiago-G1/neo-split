#include "serve.h"

#include "draft.h"
#include "engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {
int argmax_row(const float * v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) if (v[i] > v[best]) best = i;
    return best;
}

struct SampleParams {
    uint64_t seed = 42;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    bool greedy = true;
};

// Qwen4 keeps its snapshot state in pinned host RAM. Fall back to pageable
// memory if locking the full 24-checkpoint ring would exhaust host memory.
struct HostStateBuf {
    uint8_t * ptr = nullptr;
    size_t bytes = 0;
    bool pinned = false;
    HostStateBuf() = default;
    ~HostStateBuf() { release(); }
    HostStateBuf(const HostStateBuf &) = delete;
    HostStateBuf & operator=(const HostStateBuf &) = delete;
    HostStateBuf(HostStateBuf && o) noexcept : ptr(o.ptr), bytes(o.bytes), pinned(o.pinned) {
        o.ptr = nullptr; o.bytes = 0; o.pinned = false;
    }
    HostStateBuf & operator=(HostStateBuf && o) noexcept {
        if (this != &o) {
            release();
            ptr = o.ptr; bytes = o.bytes; pinned = o.pinned;
            o.ptr = nullptr; o.bytes = 0; o.pinned = false;
        }
        return *this;
    }
    void release() {
        if (ptr) {
            if (pinned) cudaFreeHost(ptr);
            else delete[] ptr;
        }
        ptr = nullptr; bytes = 0; pinned = false;
    }
    void resize(size_t n) {
        if (ptr && bytes == n) return;
        release();
        if (!n) return;
        cudaError_t e = cudaMallocHost((void **) &ptr, n);
        if (e == cudaSuccess) {
            bytes = n; pinned = true;
        } else {
            cudaGetLastError();
            ptr = new uint8_t[n];
            bytes = n; pinned = false;
        }
    }
    uint8_t * data() { return ptr; }
    const uint8_t * data() const { return ptr; }
};

int sample_row(const float * logits, int n, const SampleParams & p, std::mt19937_64 & rng) {
    if (p.greedy) return argmax_row(logits, n);
    float mx = logits[0];
    for (int i = 1; i < n; ++i) if (logits[i] > mx) mx = logits[i];
    const float inv_t = 1.0f / p.temperature;
    std::vector<std::pair<float, int>> cand;
    cand.reserve((size_t) n);
    for (int i = 0; i < n; ++i) {
        const float x = (logits[i] - mx) * inv_t;
        if (x < -80.0f) continue;
        cand.push_back({std::exp(x), i});
    }
    if (cand.empty()) return argmax_row(logits, n);
    auto by_prob = [](const std::pair<float, int> & a, const std::pair<float, int> & b) {
        return a.first > b.first;
    };
    if (p.top_k > 0 && (int) cand.size() > p.top_k) {
        std::nth_element(cand.begin(), cand.begin() + p.top_k, cand.end(), by_prob);
        cand.resize((size_t) p.top_k);
    }
    std::sort(cand.begin(), cand.end(), by_prob);
    double total = 0.0;
    for (const auto & c : cand) total += c.first;
    if (total <= 0.0) return argmax_row(logits, n);
    if (p.top_p > 0.0f && p.top_p < 1.0f) {
        const double cutoff = total * (double) p.top_p;
        double acc = 0.0;
        size_t keep = 0;
        while (keep < cand.size()) {
            acc += cand[keep].first;
            ++keep;
            if (acc >= cutoff) break;
        }
        if (keep < cand.size()) cand.resize(keep);
        total = acc;
    }
    std::uniform_real_distribution<double> dist(0.0, total);
    const double r = dist(rng);
    double acc = 0.0;
    for (const auto & c : cand) {
        acc += c.first;
        if (r <= acc) return c.second;
    }
    return cand.back().second;
}
}

int serve_loop(const std::string & model, const std::string & draft_path,
               int max_ctx, int max_chunk, int n_draft) {
    if (max_ctx <= 0 || max_chunk < 8 || n_draft <= 0) {
        std::cerr << "serve: bad args\n";
        return 2;
    }
    MuseEngineOptions opt;
    opt.max_ctx = max_ctx;
    opt.max_chunk = max_chunk;
    opt.decode_mode = true;
    if (const char * e = std::getenv("MUSE_SERVE_DECODE_MODE")) {
        opt.decode_mode = std::atoi(e) != 0;
    }
    opt.need_all_logits = true;
    opt.preload_emb_ram = true;
    opt.capture_layers = {2, 14, 26, 38, 50};
    MuseEngine eng(model, opt);
    DFlashDraft draft(draft_path, eng, max_ctx, max_chunk);
    eng.preload_head_split();
    eng.setup_decode_weight_cache();
    const int vocab = eng.n_vocab();
    std::vector<float> logits((size_t) vocab);

    constexpr int kPromptTail = 2048 + 16;
    const bool prefix_cache_enabled = []() {
        const char * e = std::getenv("MUSE_PREFIX_CACHE");
        return !(e && std::atoi(e) == 0);
    }();
    const int swa_capacity = prefix_cache_enabled ? eng.swa_capacity() : 0;
    const int draft_capacity = prefix_cache_enabled ? draft.kv_capacity() : 0;
    constexpr int kStateChunk = 256;
    const size_t full_row_bytes = prefix_cache_enabled ? eng.full_kv_row_bytes() : 0;
    const size_t kv_budget = []() {
        const char * e = std::getenv("MUSE_SNAP_KV_MB");
        long long mb = e ? std::atoll(e) : 2048;
        if (mb < 0) mb = 0;
        return (size_t) mb * 1024 * 1024;
    }();
    // Four Hermes subagents interleave independent prompt chains. Qwen4's 24
    // snapshots fit ~6 per agent; 32 keeps ~8 per agent while the LRU below
    // protects the latest state of each active chain.
    const int max_checkpoints = []() {
        const char * e = std::getenv("MUSE_PROMPT_CHECKPOINTS");
        int v = e ? std::atoi(e) : 32;
        if (v < 1) v = 1;
        if (v > 64) v = 64;
        return v;
    }();
    const int hot_slots = []() {
        const char * e = std::getenv("MUSE_HOT_STATES");
        int v = e ? std::atoi(e) : 8;
        if (v < 0) v = 0;
        if (v > 8) v = 8;
        return v;
    }();
    const bool prefix_debug = []() {
        const char * e = std::getenv("MUSE_PREFIX_DEBUG");
        return e && std::atoi(e) != 0;
    }();
    struct KvBlock {
        int start = 0;
        int rows = 0;
        std::unique_ptr<uint8_t[]> buf;  // compact rows for this interval
    };
    struct StateBlockPool {
        std::map<int, std::deque<HostStateBuf>> swa, draft;
        int cap = 0;
    };
    struct StateBlock {
        int start = 0;
        int rows = 0;
        bool is_swa = false;
        HostStateBuf buf;
        std::shared_ptr<StateBlockPool> pool;
        ~StateBlock() {
            if (!pool || rows <= 0) return;
            try {
                auto & m = is_swa ? pool->swa : pool->draft;
                auto it = m.find(rows);
                if (it == m.end()) {
                    if (pool->cap > 0) {
                        std::deque<HostStateBuf> q;
                        q.push_back(std::move(buf));
                        m.emplace(rows, std::move(q));
                    }
                } else if ((int) it->second.size() < pool->cap) {
                    it->second.push_back(std::move(buf));
                }
            } catch (...) {
            }
        }
    };
    struct Checkpoint {
        std::vector<int> prompt;
        std::vector<float> logits;
        std::vector<std::shared_ptr<StateBlock>> swa_blocks;
        std::vector<std::shared_ptr<StateBlock>> draft_blocks;
        std::vector<std::shared_ptr<KvBlock>> kv_blocks;  // sorted, covers [kv_start, len)
        int kv_start = 0;  // rows below this still live in the GPU prefix
        int lcp = 0;
        int hot_slot = -1;
        bool shared_prefix = false;
        bool chain_head = false;
        uint64_t chain_id = 0;
        uint64_t id = 0;
        std::vector<uint64_t> prefix_ids;
        uint64_t last_used = 0;
    };
    std::vector<Checkpoint> checkpoints;
    uint64_t checkpoint_clock = 0;
    uint64_t chain_clock = 0;
    uint64_t checkpoint_id_clock = 0;
    int last_snap = -1;
    auto state_pool = std::make_shared<StateBlockPool>();
    if (prefix_cache_enabled) {
        const int pre = std::min(max_checkpoints, 32);
        state_pool->cap = pre;
        try {
            for (int i = 0; i < pre; ++i) {
                HostStateBuf a, b;
                a.resize(eng.swa_rows_bytes(std::min(kStateChunk, swa_capacity)));
                b.resize(draft.kv_rows_bytes(std::min(kStateChunk, draft_capacity)));
                state_pool->swa[std::min(kStateChunk, swa_capacity)].push_back(std::move(a));
                state_pool->draft[std::min(kStateChunk, draft_capacity)].push_back(std::move(b));
            }
        } catch (...) {
            state_pool->swa.clear();
            state_pool->draft.clear();
        }
    }
    auto recycle_checkpoint = [&](Checkpoint & cp) {
        cp.swa_blocks.clear();
        cp.draft_blocks.clear();
        cp.kv_blocks.clear();
        cp.hot_slot = -1;
    };
    auto make_swa_block = [&](int start, int rows) {
        auto b = std::make_shared<StateBlock>();
        b->start = start;
        b->rows = rows;
        b->is_swa = true;
        b->pool = state_pool;
        auto it = state_pool->swa.find(rows);
        if (it != state_pool->swa.end() && !it->second.empty()) {
            b->buf = std::move(it->second.back());
            it->second.pop_back();
        } else {
            b->buf.resize(eng.swa_rows_bytes(rows));
        }
        eng.begin_save_swa_rows_async(b->buf.data(), start, rows);
        return b;
    };
    auto make_draft_block = [&](int start, int rows) {
        auto b = std::make_shared<StateBlock>();
        b->start = start;
        b->rows = rows;
        b->is_swa = false;
        b->pool = state_pool;
        auto it = state_pool->draft.find(rows);
        if (it != state_pool->draft.end() && !it->second.empty()) {
            b->buf = std::move(it->second.back());
            it->second.pop_back();
        } else {
            b->buf.resize(draft.kv_rows_bytes(rows));
        }
        draft.begin_save_kv_rows_async(b->buf.data(), start, rows);
        return b;
    };
    auto build_state_blocks = [&](Checkpoint & cp, int parent, int prev_len, int n_prompt) {
        const int swa_chunks = (swa_capacity + kStateChunk - 1) / kStateChunk;
        const int draft_chunks = (draft_capacity + kStateChunk - 1) / kStateChunk;
        auto mark_changed = [&](int capacity, int start_pos, int end_pos, bool all) {
            std::vector<char> changed((size_t) ((capacity + kStateChunk - 1) / kStateChunk), 0);
            if (all || end_pos - start_pos >= capacity) {
                std::fill(changed.begin(), changed.end(), 1);
                return changed;
            }
            for (int p = start_pos; p < end_pos; ++p) {
                changed[(size_t) ((p % capacity) / kStateChunk)] = 1;
            }
            return changed;
        };
        auto swa_changed = mark_changed(swa_capacity, prev_len, n_prompt, parent < 0);
        auto draft_changed = mark_changed(draft_capacity, prev_len, n_prompt,
                                          parent < 0 || (n_prompt - prev_len) > kPromptTail);
        if (parent >= 0) {
            cp.swa_blocks = checkpoints[parent].swa_blocks;
            cp.draft_blocks = checkpoints[parent].draft_blocks;
        } else {
            cp.swa_blocks.assign((size_t) swa_chunks, nullptr);
            cp.draft_blocks.assign((size_t) draft_chunks, nullptr);
        }
        for (int i = 0; i < swa_chunks; ++i) {
            if (parent >= 0 && !swa_changed[(size_t) i]) continue;
            const int start = i * kStateChunk;
            const int rows = std::min(kStateChunk, swa_capacity - start);
            cp.swa_blocks[(size_t) i] = make_swa_block(start, rows);
        }
        for (int i = 0; i < draft_chunks; ++i) {
            if (parent >= 0 && !draft_changed[(size_t) i]) continue;
            const int start = i * kStateChunk;
            const int rows = std::min(kStateChunk, draft_capacity - start);
            cp.draft_blocks[(size_t) i] = make_draft_block(start, rows);
        }
    };
    auto restore_swa_blocks = [&](const Checkpoint & cp) {
        std::vector<const void *> hosts;
        std::vector<int> starts, rows;
        hosts.reserve(cp.swa_blocks.size());
        starts.reserve(cp.swa_blocks.size());
        rows.reserve(cp.swa_blocks.size());
        for (const auto & b : cp.swa_blocks) {
            hosts.push_back(b->buf.data());
            starts.push_back(b->start);
            rows.push_back(b->rows);
        }
        eng.restore_swa_blocks(hosts.data(), starts.data(), rows.data(), (int) hosts.size());
    };
    auto restore_draft_blocks = [&](const Checkpoint & cp) {
        std::vector<const uint8_t *> hosts;
        std::vector<int> starts, rows;
        hosts.reserve(cp.draft_blocks.size());
        starts.reserve(cp.draft_blocks.size());
        rows.reserve(cp.draft_blocks.size());
        for (const auto & b : cp.draft_blocks) {
            hosts.push_back(b->buf.data());
            starts.push_back(b->start);
            rows.push_back(b->rows);
        }
        draft.restore_kv_blocks(hosts.data(), starts.data(), rows.data(), (int) hosts.size());
    };
    auto make_kv_block = [&](int start, int rows) {
        auto b = std::make_shared<KvBlock>();
        b->start = start;
        b->rows = rows;
        b->buf.reset(new uint8_t[eng.full_kv_state_bytes(rows)]);
        eng.save_full_kv_rows(b->buf.get(), rows, start, 0, rows);
        return b;
    };
    auto unique_kv_bytes = [&]() {
        std::vector<const KvBlock *> seen;
        size_t total = 0;
        for (const auto & cp : checkpoints) {
            for (const auto & b : cp.kv_blocks) {
                if (std::find(seen.begin(), seen.end(), b.get()) == seen.end()) {
                    seen.push_back(b.get());
                    total += eng.full_kv_state_bytes(b->rows);
                }
            }
        }
        return total;
    };
    bool hot_tried = false, hot_ready = false;
    auto ensure_hot_cache = [&]() {
        if (hot_tried) return hot_ready;
        hot_tried = true;
        if (hot_slots <= 0) return false;
        try {
            const bool draft_ok = draft.init_kv_cache(hot_slots);
            const bool swa_ok = eng.init_swa_cache(hot_slots);
            hot_ready = draft_ok && swa_ok;
        } catch (...) {
            hot_ready = false;
        }
        return hot_ready;
    };
    auto assign_hot_slot = [&](Checkpoint & cp, int parent) {
        if (!ensure_hot_cache()) return;
        auto free_slot = [&]() {
            std::vector<char> used((size_t) hot_slots, 0);
            for (const auto & c : checkpoints) {
                if (c.hot_slot >= 0 && c.hot_slot < hot_slots) used[(size_t) c.hot_slot] = 1;
            }
            for (int i = 0; i < hot_slots; ++i) {
                if (!used[(size_t) i]) return i;
            }
            return -1;
        };
        int slot = -1;
        int parent_hot = -1;
        if (parent >= 0 && parent < (int) checkpoints.size() &&
            !checkpoints[parent].shared_prefix) {
            parent_hot = checkpoints[parent].hot_slot;
        }
        slot = free_slot();
        if (slot < 0 && parent_hot >= 0) {
            slot = parent_hot;
            checkpoints[parent].hot_slot = -1;
        }
        if (slot < 0 && cp.chain_id != 0) {
            for (auto & c : checkpoints) {
                if (c.chain_id == cp.chain_id && c.hot_slot >= 0) {
                    slot = c.hot_slot;
                    c.hot_slot = -1;
                    break;
                }
            }
        }
        if (slot < 0) {
            for (int pass = 0; pass < 3 && slot < 0; ++pass) {
                uint64_t oldest = ~0ull;
                int victim = -1;
                for (int i = 0; i < (int) checkpoints.size(); ++i) {
                    const auto & c = checkpoints[i];
                    if (c.hot_slot < 0 || c.hot_slot >= hot_slots) continue;
                    if (pass == 0 && (c.chain_head || c.shared_prefix)) continue;
                    if (pass == 1 && c.shared_prefix) continue;
                    if (c.last_used <= oldest) {
                        oldest = c.last_used;
                        victim = i;
                    }
                }
                if (victim >= 0) {
                    slot = checkpoints[victim].hot_slot;
                    checkpoints[victim].hot_slot = -1;
                }
            }
        }
        if (slot >= 0) {
            if (cp.shared_prefix) {
                for (auto & c : checkpoints) if (c.shared_prefix) c.chain_head = false;
            } else if (cp.chain_id != 0) {
                for (auto & c : checkpoints) if (c.chain_id == cp.chain_id) c.chain_head = false;
            }
            cp.hot_slot = slot;
            cp.chain_head = true;
            eng.save_swa_cache(slot);
            draft.save_kv_cache(slot);
        }
    };

    std::cout << "READY vocab=" << vocab << " layers=" << eng.n_layers()
              << " max_ctx=" << max_ctx << " max_chunk=" << max_chunk
              << " n_draft=" << n_draft << "\n" << std::flush;

    std::string cmd;
    while (std::cin >> cmd) {
        if (cmd == "PING") {
            std::cout << "PONG\n" << std::flush;
            continue;
        }
        if (cmd == "QUIT") break;
        if (cmd == "SNAP") {
            int n = 0;
            if (!(std::cin >> n) || n <= 0 || n >= max_ctx) {
                std::cout << "ERROR bad snap header\n" << std::flush;
                break;
            }
            std::vector<int> sids((size_t) n);
            for (int i = 0; i < n; ++i) std::cin >> sids[i];
            try {
                if (!prefix_cache_enabled) {
                    std::cout << "SNAP OK hit=0\n" << std::flush;
                    continue;
                }
                eng.wait_state_saves();
                draft.wait_kv_saves();
                int hit = -1;
                if (last_snap >= 0 && last_snap < (int) checkpoints.size() &&
                    checkpoints[last_snap].prompt == sids) {
                    hit = last_snap;
                } else {
                    for (int i = 0; i < (int) checkpoints.size(); ++i) {
                        if (checkpoints[i].prompt == sids) { hit = i; break; }
                    }
                }
                if (hit >= 0) {
                    last_snap = hit;
                    checkpoints[hit].last_used = ++checkpoint_clock;
                    if (prefix_debug) {
                        std::fprintf(stderr, "prefix_cache: snap n=%d hit=1\n", n);
                    }
                    std::cout << "SNAP OK hit=1\n" << std::flush;
                    continue;
                }
                // A new system prefix invalidates the old shared KV layout; begin
                // from a clean checkpoint set and warm the prefix once.
                for (auto & cp : checkpoints) recycle_checkpoint(cp);
                checkpoints.clear();
                last_snap = -1;
                const int tail = std::min(n, kPromptTail);
                const int tail_start = n - tail;
                if (tail_start > 0) {
                    eng.set_capture_enabled(false);
                    eng.prefill(sids.data(), tail_start, 0, false, nullptr);
                    eng.set_capture_enabled(true);
                    eng.prefill(sids.data() + tail_start, tail, tail_start, true, logits.data());
                } else {
                    eng.set_capture_enabled(true);
                    eng.prefill(sids.data(), n, 0, true, logits.data());
                }
                if (eng.captured_tokens() != tail) {
                    throw std::runtime_error("snap: capture size mismatch");
                }
                const float * f = eng.captured_features();
                draft.inject(f, tail, tail_start);
                Checkpoint cp;
                cp.prompt = sids;
                cp.kv_start = n;
                cp.chain_id = 0;
                cp.shared_prefix = true;
                cp.id = ++checkpoint_id_clock;
                cp.last_used = ++checkpoint_clock;
                cp.logits = logits;
                build_state_blocks(cp, -1, 0, n);
                assign_hot_slot(cp, -1);
                checkpoints.push_back(std::move(cp));
                last_snap = (int) checkpoints.size() - 1;
                if (prefix_debug) {
                    std::fprintf(stderr, "prefix_cache: snap n=%d hit=0\n", n);
                }
                std::cout << "SNAP OK hit=0\n" << std::flush;
            } catch (const std::exception & e) {
                std::cout << "ERROR " << e.what() << "\n" << std::flush;
                return 1;
            }
            continue;
        }
        if (cmd != "GEN" && cmd != "GEN2") {
            std::cout << "ERROR unknown command\n" << std::flush;
            break;
        }
        const bool with_sampler = cmd == "GEN2";
        int n_prompt = 0, max_new = 0, n_stops = 0;
        if (!(std::cin >> n_prompt >> max_new >> n_stops)) {
            std::cout << "ERROR bad request header\n" << std::flush;
            break;
        }
        if (n_prompt <= 0 || max_new <= 0 || n_stops < 0) {
            std::cout << "ERROR bad request args\n" << std::flush;
            break;
        }
        SampleParams sp;
        if (with_sampler) {
            double temp = 0.0, top_p = 1.0;
            if (!(std::cin >> sp.seed >> temp >> top_p >> sp.top_k)) {
                std::cout << "ERROR bad sampler header\n" << std::flush;
                break;
            }
            sp.temperature = (float) temp;
            sp.top_p = (float) top_p;
            sp.greedy = !(sp.temperature > 0.0f) || sp.top_k == 1;
        }
        std::vector<int> stops((size_t) n_stops);
        for (int i = 0; i < n_stops; ++i) std::cin >> stops[i];
        std::vector<int> ids((size_t) n_prompt);
        for (int i = 0; i < n_prompt; ++i) std::cin >> ids[i];
        const auto t0 = std::chrono::steady_clock::now();
        try {
            if (!std::cin) throw std::runtime_error("short request");
            if (n_prompt >= max_ctx) throw std::runtime_error("context overflow");
            std::cout << "BEGIN " << n_prompt << " " << max_new << "\n";

            const int tail = std::min(n_prompt, kPromptTail);
            const int tail_start = n_prompt - tail;
            int best = -1;
            int prev_len = 0;
            bool identical = false, reuse = false;
            if (prefix_cache_enabled) {
                eng.wait_state_saves();
                draft.wait_kv_saves();
                for (auto & cp : checkpoints) {
                    const size_t m = std::min(cp.prompt.size(), ids.size());
                    size_t i = 0;
                    while (i < m && cp.prompt[i] == ids[i]) ++i;
                    cp.lcp = (int) i;
                }
                auto choose_best = [&]() {
                    int b = -1;
                    for (int i = 0; i < (int) checkpoints.size(); ++i) {
                        if (checkpoints[i].lcp == (int) checkpoints[i].prompt.size() &&
                            (b < 0 || checkpoints[i].prompt.size() >
                                      checkpoints[b].prompt.size())) b = i;
                    }
                    return b;
                };
                auto projected_kv_bytes = [&]() {
                    size_t total = unique_kv_bytes();
                    std::vector<std::vector<std::pair<int, int>>> ranges(checkpoints.size());
                    std::map<uint64_t, int> by_id;
                    for (int i = 0; i < (int) checkpoints.size(); ++i) {
                        by_id[checkpoints[i].id] = i;
                        for (const auto & b : checkpoints[i].kv_blocks) {
                            ranges[i].push_back({b->start, b->rows});
                        }
                    }
                    for (int i = 0; i < (int) checkpoints.size(); ++i) {
                        const auto & cp = checkpoints[i];
                        const int c = cp.lcp;
                        const int old_start = cp.kv_start;
                        if (c >= old_start) continue;
                        std::vector<std::pair<int, int>> cands;
                        for (uint64_t pid : cp.prefix_ids) {
                            auto it = by_id.find(pid);
                            if (it == by_id.end() || it->second == i) continue;
                            for (const auto & r : ranges[it->second]) {
                                if (r.first >= c && r.first + r.second <= old_start) {
                                    cands.push_back(r);
                                }
                            }
                        }
                        std::sort(cands.begin(), cands.end());
                        int cur = c;
                        for (const auto & r : cands) {
                            if (cur >= old_start) break;
                            if (r.first < cur) continue;
                            if (r.first > cur) {
                                total += (size_t) (r.first - cur) * full_row_bytes;
                                ranges[i].push_back({cur, r.first - cur});
                                cur = r.first;
                            }
                            if (r.first == cur) {
                                ranges[i].push_back(r);
                                cur += r.second;
                            }
                        }
                        if (cur < old_start) {
                            total += (size_t) (old_start - cur) * full_row_bytes;
                            ranges[i].push_back({cur, old_start - cur});
                        }
                    }
                    return total;
                };
                // Only rows that leave the shared GPU prefix are backed up; count
                // unique shared blocks, not the same prefix once per checkpoint.
                for (;;) {
                    best = choose_best();
                    if (checkpoints.empty() || projected_kv_bytes() <= kv_budget) break;
                    std::map<uint64_t, int> chain_counts;
                    for (const auto & cp : checkpoints) ++chain_counts[cp.chain_id];
                    int victim = -1;
                    uint64_t oldest = ~0ull;
                    for (int pass = 0; pass < 2 && victim < 0; ++pass) {
                        for (int i = 0; i < (int) checkpoints.size(); ++i) {
                            if (i == best) continue;
                            const auto & cp = checkpoints[i];
                            if (pass == 0 && chain_counts[cp.chain_id] <= 1) continue;
                            const int first_host = std::min(cp.lcp, cp.kv_start);
                            if (first_host < (int) cp.prompt.size() && cp.last_used <= oldest) {
                                oldest = cp.last_used;
                                victim = i;
                            }
                        }
                    }
                    if (victim < 0) break;
                    recycle_checkpoint(checkpoints[victim]);
                    checkpoints.erase(checkpoints.begin() + victim);
                }
                best = choose_best();
                std::map<uint64_t, int> by_id;
                for (int j = 0; j < (int) checkpoints.size(); ++j) by_id[checkpoints[j].id] = j;
                for (int ci = 0; ci < (int) checkpoints.size(); ++ci) {
                    auto & cp = checkpoints[ci];
                    const int len = (int) cp.prompt.size();
                    const int c = cp.lcp;
                    const int old_start = cp.kv_start;
                    if (c >= old_start) continue;
                    std::vector<std::shared_ptr<KvBlock>> cands;
                    for (uint64_t pid : cp.prefix_ids) {
                        auto it = by_id.find(pid);
                        if (it == by_id.end() || it->second == ci) continue;
                        const auto & d = checkpoints[it->second];
                        if (d.kv_blocks.empty()) continue;
                        for (const auto & b : d.kv_blocks) {
                            if (b->start >= c && b->start + b->rows <= old_start) {
                                cands.push_back(b);
                            }
                        }
                    }
                    std::sort(cands.begin(), cands.end(),
                              [](const std::shared_ptr<KvBlock> & a,
                                 const std::shared_ptr<KvBlock> & b) {
                                  return a->start < b->start;
                              });
                    std::vector<std::shared_ptr<KvBlock>> added;
                    int cur = c;
                    for (const auto & b : cands) {
                        if (cur >= old_start) break;
                        if (b->start < cur) continue;
                        if (b->start > cur) {
                            added.push_back(make_kv_block(cur, b->start - cur));
                            cur = b->start;
                        }
                        if (b->start == cur) {
                            added.push_back(b);
                            cur += b->rows;
                        }
                    }
                    if (cur < old_start) {
                        added.push_back(make_kv_block(cur, old_start - cur));
                    }
                    added.insert(added.end(), cp.kv_blocks.begin(), cp.kv_blocks.end());
                    std::sort(added.begin(), added.end(),
                              [](const std::shared_ptr<KvBlock> & a,
                                 const std::shared_ptr<KvBlock> & b) {
                                  return a->start < b->start;
                              });
                    cp.kv_blocks = std::move(added);
                    cp.kv_start = c;
                }
                if (best >= 0 && checkpoints[best].kv_start < (int) checkpoints[best].prompt.size()) {
                    auto & cp = checkpoints[best];
                    const int len = (int) cp.prompt.size();
                    for (const auto & b : cp.kv_blocks) {
                        eng.restore_full_kv_rows(b->buf.get(), b->rows, b->start, 0, b->rows);
                    }
                    cp.kv_blocks.clear();
                    cp.kv_start = len;
                }
                best = choose_best();
                if (best >= 0) {
                    checkpoints[best].last_used = ++checkpoint_clock;
                    prev_len = (int) checkpoints[best].prompt.size();
                    identical = (prev_len == n_prompt);
                    reuse = !identical;
                }
            }
            if (prefix_debug) {
                size_t parked = 0;
                for (const auto & cp : checkpoints) {
                    parked += cp.kv_start < (int) cp.prompt.size() ? 1 : 0;
                }
                std::fprintf(stderr,
                             "prefix_cache: new=%d old=%d reuse=%d identical=%d cps=%zu parked=%zu kv_mb=%.1f\n",
                             n_prompt, prev_len, reuse ? 1 : 0, identical ? 1 : 0,
                             checkpoints.size(), parked,
                             (double) unique_kv_bytes() / (1024.0 * 1024.0));
            }
            if (identical) {
                const Checkpoint & cp = checkpoints[best];
                if (cp.hot_slot >= 0) {
                    eng.restore_swa_cache(cp.hot_slot);
                    draft.restore_kv_cache(cp.hot_slot);
                } else {
                    restore_swa_blocks(cp);
                    restore_draft_blocks(cp);
                }
                logits = cp.logits;
            } else if (reuse) {
                const Checkpoint & cp = checkpoints[best];
                if (cp.hot_slot >= 0) eng.restore_swa_cache(cp.hot_slot);
                else restore_swa_blocks(cp);
                const int suffix_len = n_prompt - prev_len;
                if (suffix_len > tail) {
                    const int captured_start = n_prompt - tail;
                    eng.set_capture_enabled(false);
                    eng.prefill(ids.data() + prev_len, captured_start - prev_len, prev_len, false, nullptr);
                    eng.set_capture_enabled(true);
                    eng.prefill(ids.data() + captured_start, tail, captured_start, true, logits.data());
                    if (eng.captured_tokens() != tail) {
                        throw std::runtime_error("prefix cache: capture size mismatch");
                    }
                    const float * f = eng.captured_features();
                    draft.inject(f, tail, captured_start);
                } else {
                    if (cp.hot_slot >= 0) draft.restore_kv_cache(cp.hot_slot);
                    else restore_draft_blocks(cp);
                    eng.set_capture_enabled(true);
                    eng.prefill(ids.data() + prev_len, suffix_len, prev_len, true, logits.data());
                    if (eng.captured_tokens() != suffix_len) {
                        throw std::runtime_error("prefix cache: capture size mismatch");
                    }
                    const float * f = eng.captured_features();
                    draft.inject(f, suffix_len, prev_len);
                }
            } else {
                const int prefix = n_prompt - tail;
                if (prefix > 0) {
                    eng.set_capture_enabled(false);
                    eng.prefill(ids.data(), prefix, 0, false, nullptr);
                    eng.set_capture_enabled(true);
                    eng.prefill(ids.data() + prefix, tail, prefix, true, logits.data());
                } else {
                    eng.set_capture_enabled(true);
                    eng.prefill(ids.data(), n_prompt, 0, true, logits.data());
                }
                if (eng.captured_tokens() != tail) {
                    throw std::runtime_error("prefix cache: capture size mismatch");
                }
                const float * f = eng.captured_features();
                draft.inject(f, tail, tail_start);
            }
            if (prefix_cache_enabled && !identical) {
                // Save the end-of-prompt state before generation overwrites SWA/draft rings.
                Checkpoint cp;
                cp.prompt = ids;
                cp.kv_start = (int) ids.size();
                cp.id = ++checkpoint_id_clock;
                if (best >= 0) {
                    cp.prefix_ids = checkpoints[best].prefix_ids;
                    cp.prefix_ids.push_back(checkpoints[best].id);
                    if (checkpoints[best].chain_id != 0) {
                        cp.chain_id = checkpoints[best].chain_id;
                    } else {
                        cp.chain_id = ++chain_clock;
                    }
                } else {
                    cp.chain_id = ++chain_clock;
                }
                cp.last_used = ++checkpoint_clock;
                cp.logits = logits;
                build_state_blocks(cp, best, prev_len, n_prompt);
                assign_hot_slot(cp, best);
                checkpoints.push_back(std::move(cp));
                while ((int) checkpoints.size() > max_checkpoints) {
                    std::map<uint64_t, int> chain_counts;
                    for (const auto & c : checkpoints) ++chain_counts[c.chain_id];
                    int victim = -1;
                    uint64_t oldest = ~0ull;
                    for (int pass = 0; pass < 2 && victim < 0; ++pass) {
                        for (int i = 0; i < (int) checkpoints.size(); ++i) {
                            const auto & c = checkpoints[i];
                            if (pass == 0 && chain_counts[c.chain_id] <= 1) continue;
                            if (c.last_used <= oldest) {
                                oldest = c.last_used;
                                victim = i;
                            }
                        }
                    }
                    if (victim < 0) victim = 0;
                    recycle_checkpoint(checkpoints[victim]);
                    checkpoints.erase(checkpoints.begin() + victim);
                }
            }

            int generated = 0;
            const char * reason = "max_new";
            int rounds = 0, drafted_total = 0, accepted_total = 0;
            auto is_stop = [&](int t) {
                for (int s : stops) if (t == s) return true;
                return false;
            };
            auto emit = [&](int t) -> bool {
                std::cout << "TOK " << t << "\n" << std::flush;
                ++generated;
                if (is_stop(t)) { reason = "stop"; return true; }
                if (generated >= max_new) { reason = "max_new"; return true; }
                return false;
            };

            if (!sp.greedy) {
                // Sampling needs the full target distribution per token, so speculative
                // verification is only used for the greedy path.
                std::mt19937_64 rng(sp.seed);
                int tok = sample_row(logits.data(), vocab, sp, rng);
                bool done = emit(tok);
                int pos = n_prompt;
                while (!done) {
                    if (pos >= max_ctx) { reason = "ctx"; break; }
                    eng.prefill(&tok, 1, pos, true, logits.data());
                    ++pos;
                    tok = sample_row(logits.data(), vocab, sp, rng);
                    done = emit(tok);
                }
            } else {
                int tok = argmax_row(logits.data(), vocab);
                bool done = emit(tok);
                int pos0 = n_prompt;
                while (!done) {
                    if (pos0 + 1 >= max_ctx) { reason = "ctx"; break; }
                    const int dmax = std::min(n_draft, max_ctx - pos0 - 1);
                    std::vector<int> drafts;
                    draft.draft_greedy(tok, pos0, dmax, drafts);
                    if (drafts.empty()) { reason = "ctx"; break; }
                    const int n_verify = 1 + (int) drafts.size();
                    if (pos0 + n_verify > max_ctx) { reason = "ctx"; break; }
                    std::vector<int> batch((size_t) n_verify);
                    batch[0] = tok;
                    for (int i = 0; i < (int) drafts.size(); ++i) batch[1 + i] = drafts[i];

                    eng.prefill(batch.data(), n_verify, pos0, false, nullptr);
                    std::vector<int> pred_ids((size_t) n_verify);
                    std::exception_ptr inject_ep, verify_ep;
                    const float * verify_feats = eng.captured_features();
                    std::thread inject_thread([&]() {
                        try {
                            draft.inject(verify_feats, n_verify, pos0);
                        } catch (...) {
                            inject_ep = std::current_exception();
                        }
                    });
                    try {
                        eng.verify_argmax_last_chunk(n_verify, pred_ids.data());
                    } catch (...) {
                        verify_ep = std::current_exception();
                    }
                    inject_thread.join();
                    if (inject_ep) std::rethrow_exception(inject_ep);
                    if (verify_ep) std::rethrow_exception(verify_ep);

                    int accepted = 0;
                    bool mismatch = false;
                    int correction = -1;
                    for (int i = 0; i < (int) drafts.size(); ++i) {
                        if (pred_ids[i] == drafts[i]) {
                            ++accepted;
                        } else {
                            correction = pred_ids[i];
                            mismatch = true;
                            break;
                        }
                    }
                    if (!mismatch) correction = pred_ids[drafts.size()];
                    for (int i = 0; i < accepted && !done; ++i) done = emit(drafts[i]);
                    if (!done) done = emit(correction);
                    ++rounds;
                    drafted_total += (int) drafts.size();
                    accepted_total += accepted;
                    pos0 += accepted + 1;
                    tok = correction;
                    if (done) break;
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            std::cout << "END " << reason << " " << generated << " " << ms << " "
                      << rounds << " " << drafted_total << " " << accepted_total << "\n"
                      << std::flush;
        } catch (const std::exception & e) {
            std::cout << "ERROR " << e.what() << "\n" << std::flush;
            std::cerr << "serve: " << e.what() << "\n";
            return 1;
        }
    }
    return 0;
}
