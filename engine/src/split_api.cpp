// Project Neo: C API for the two-card layer split (solo_split_server). One context, one sequence, two Models.
// No MTP, no drafting, no parking: those stay in the single-card Generator.
#include "model.h"
#include "sample.h"
#include "vision.h"
#include "util.h"

#include <algorithm>
#include <unordered_map>
#include <condition_variable>
#include <cstdio>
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

struct SplitCtx {
    std::unique_ptr<Model> a, b;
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
    long long spec_try = 0, spec_hit = 0;
    // MTP drafting: the last stage carries the MTP block (SOLO_SPLIT_MTP=1); the draft chain uses its
    // logits exactly like the single-card Generator does.
    bool mtp = false;
    int mtp_max = 3;
    float mtp_gate = 0.7f;
    double macc_s = 6, macc_t = 10;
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
    std::vector<int> stop;
    SampleParams sp;
    uint64_t seed = 0;
    int pos = 0, last = -1;
    std::vector<int> seq;  // every token the two stages have processed, for append-only prefix reuse
    long budget = -1;
    bool stopped = false;
    float* pbuf[2] = {nullptr, nullptr};  // pinned residual, two chunks in flight
    int hc = 0, batch = 0;
    std::unique_ptr<Vision> vis;  // the projector of the first stage, opened on first use
};

extern "C" {

void* solo_split_open(const char* path, int ctx, int batch, int split) {
    try {
        auto c = std::make_unique<SplitCtx>();
        ModelOptions oa;
        oa.device = 0;
        oa.max_ctx = ctx;
        oa.max_batch = batch;
        oa.layer_begin = 0;
        oa.layer_end = split;
        oa.logit_rows = 16;
        ModelOptions ob = oa;
        ob.device = 1;
        ob.layer_begin = split;
        ob.layer_end = -1;
        ob.load_mtp = getenv("SOLO_SPLIT_MTP") && atoi(getenv("SOLO_SPLIT_MTP")) != 0;
        c->a.reset(new Model(path, oa));
        c->b.reset(new Model(path, ob));
        c->a->activate();
        c->b->activate();
        c->mtp = c->b->opt.load_mtp;
        c->hc = c->b->hp.hc * c->b->hp.n_embd;
        {  // pipeline on by default: measured +6.9% decode over the batch lookup, tokens bit-identical
            const char* pe = getenv("SOLO_SPLIT_PIPE");
            c->pipe = !pe || atoi(pe) != 0;
        }
        if (c->pipe) {
            c->a->activate();
            CK(cudaMalloc(&c->astate, c->a->state_bytes()));
            CK(cudaMallocHost(&c->rbuf, (size_t)c->hc * 4));
            fprintf(stderr, "solo_split: pipeline speculation on, A state %.1f MB\n", c->a->state_bytes() / 1e6);
        }
        c->batch = c->b->opt.max_batch;
        CK(cudaMallocHost(&c->pbuf[0], (size_t)c->batch * c->hc * 4));
        CK(cudaMallocHost(&c->pbuf[1], (size_t)c->batch * c->hc * 4));
        return c.release();
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_split_open: %s\n", e.what());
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
    auto* c = (SplitCtx*)h;
    try {
        c->sp.temp = temp;
        c->sp.top_k = top_k;
        c->sp.top_p = top_p;
        c->sp.min_p = min_p;
        c->seed = seed;
        c->stopped = false;
        if (c->a_spec) {  // A is one token ahead of the committed sequence: roll back
            c->a->activate();
            c->a->load_state_dev(c->astate);
            c->a_spec = false;
        }
        size_t k = 0;
        while (k < (size_t)n && k < c->seq.size() && toks[k] == c->seq[k]) ++k;
        if (k != c->seq.size() || k > (size_t)n) {  // the prompt does not extend what the cards hold: start over
            c->a->activate();
            c->a->reset();
            c->b->activate();
            c->b->reset();
            c->seq.clear();
            c->idx3.clear();
            c->indexed = 0;
            c->b->activate();
            if (c->mtp) c->b->mtp_reset();
            k = 0;
        }
        c->pos = (int)k;
        const int batch = c->batch;
        const int n0 = (int)k;
        const int* tk = toks + n0;
        const int tn = n - n0;
        if (tn <= 0) {
            // the prompt is already in the cards; the logits of the last processed token are the answer's input
        } else if (tn <= batch) {
            c->a->activate();
            c->a->forward(tk, tn, n0, nullptr, false);
            c->b->activate();
            c->b->forward_res(c->a->stage_res(), tn, n0, nullptr, false);
            if (c->mtp && getenv("SOLO_SPLIT_MTP")[0] != '2') c->b->mtp_catchup(tk, tn, n0);
        } else {
            struct Item { int slot, pos, count; };
            std::mutex mu;
            std::condition_variable cv;
            std::deque<int> freeq = {0, 1};
            std::deque<Item> readyq;
            bool done = false;
            std::thread ta([&] {
                for (int p = 0; p < tn;) {
                    const int m = std::min(batch, tn - p);
                    int slot;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return !freeq.empty(); });
                        slot = freeq.front();
                        freeq.pop_front();
                    }
                    c->a->activate();
                    c->a->forward(tk + p, m, n0 + p, nullptr, false);
                    memcpy(c->pbuf[slot], c->a->stage_res(), (size_t)m * c->hc * 4);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        readyq.push_back({slot, n0 + p, m});
                    }
                    cv.notify_all();
                    p += m;
                }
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
                c->b->forward_res(c->pbuf[it.slot], it.count, it.pos, nullptr, false);
                if (c->mtp && getenv("SOLO_SPLIT_MTP")[0] != '2') c->b->mtp_catchup(tk + (it.pos - n0), it.count, it.pos);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    freeq.push_back(it.slot);
                }
                cv.notify_all();
            }
            ta.join();
        }
        c->seq.insert(c->seq.end(), toks + n0, toks + n);
        c->pos = n;
        c->b->activate();
        c->b->sample(1, c->sp, c->seed, &c->last, nullptr);
        if (computed) *computed = tn;
        return c->last;
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_split_prefill: %s\n", e.what());
        return -1;
    }
}

int solo_split_step(void* h, int* out, int cap) {
    auto* c = (SplitCtx*)h;
    try {
        if (c->stopped || cap < 1) return 0;
        if (c->budget == 0) { c->stopped = true; return 0; }
        if (c->pipe && c->draft) {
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
                memcpy(c->rbuf, c->a->stage_res(), (size_t)c->hc * 4);
                c->a_spec = false;
            } else {
                c->a->activate();
                c->a->forward(&last, 1, pos, nullptr, false);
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
                        c->a->forward(&d, 1, pos + 1, nullptr, false);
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
            c->b->forward_res(c->rbuf, 1, pos, nullptr, false);
            const double dq3 = now_s();
            int s = -1;
            c->b->sample(1, c->sp, c->seed + c->pos, &s, nullptr);
            const double dq4 = now_s();
            if (tw.joinable()) tw.join();
            const double dq5 = now_s();
            if (dbg)
                fprintf(stderr, "pipe %s a=%.2f prep=%.2f b=%.2f samp=%.2f join=%.2f ms\n", hit ? "HIT " : "MISS",
                        (dq1 - dq0) * 1e3, (dq2 - dq1) * 1e3, (dq3 - dq2) * 1e3, (dq4 - dq3) * 1e3, (dq5 - dq4) * 1e3);
            if (!ok) c->a_spec = false;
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
        c->a->forward(in, 1 + K, c->pos, nullptr, false, K > 0);
        c->b->activate();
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
        for (int k = 0; k < n; ++k) c->seq.push_back(in[k]);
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
    auto* c = (SplitCtx*)h;
    try {
        if (c->a_spec) {
            c->a->activate();
            c->a->load_state_dev(c->astate);
            c->a_spec = false;
        }
        c->a->activate();
        c->a->forward(&tok, 1, c->pos, nullptr, false);
        c->b->activate();
        c->b->forward_res(c->a->stage_res(), 1, c->pos, nullptr, false);
        if (c->mtp) c->b->mtp_catchup(&tok, 1, c->pos);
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

// [steps, drafted, accepted, emitted] since open, same layout as solo_stats
void solo_split_draft_stats(void* h, long* s) {
    auto* c = (SplitCtx*)h;
    s[0] = c->n_steps;
    s[1] = c->n_drafted;
    s[2] = c->n_accepted;
    s[3] = c->n_emitted;
}

void solo_split_reset(void* h) {
    auto* c = (SplitCtx*)h;
    c->a->activate();
    c->a->reset();
    c->b->activate();
    c->b->reset();
    if (c->mtp) c->b->mtp_reset();
    c->a_spec = false;
    c->pos = 0;
    c->stopped = false;
    c->last = -1;
    c->seq.clear();
    c->idx3.clear();
    c->indexed = 0;
}

int solo_split_pos(void* h) { return ((SplitCtx*)h)->pos; }
int solo_split_ctx(void* h) { return ((SplitCtx*)h)->a->opt.max_ctx; }
int solo_split_batch(void* h) { return ((SplitCtx*)h)->a->opt.max_batch; }

void solo_split_close(void* h) {
    auto* c = (SplitCtx*)h;
    if (c->pbuf[0]) cudaFreeHost(c->pbuf[0]);
    if (c->pbuf[1]) cudaFreeHost(c->pbuf[1]);
    delete c;
}


// ---- vision: the mmproj runs on card 0 (the first stage, which also embeds), the rows go to its x0

int solo_split_vision_open(void* h, const char* mmproj) {
    auto* c = (SplitCtx*)h;
    try {
        if (!c->vis) c->vis.reset(new Vision(mmproj, 0));
        // warm-up: runs every kernel once on a small grey image, so a broken projector fails at startup and the
        // first real request does not pay the module load
        {
            const int nx = 256, ny = 256;
            const int n_tok = c->vis->n_tokens(nx, ny);
            std::vector<float> planar((size_t)3 * nx * ny, 0.f);  // (0.5 - 0.5) / 0.5 = 0
            std::vector<float> rows((size_t)n_tok * c->vis->n_embd());
            const double t0 = now_s();
            c->vis->encode(planar.data(), nx, ny, rows.data());
            double mn = 1e30, mx = -1e30;
            for (float v : rows) { if (v < mn) mn = v; if (v > mx) mx = v; }
            fprintf(stderr, "solo: vision warm-up %dx%d -> %d rows in %.0f ms (%.3f..%.3f)\n", nx, ny, n_tok,
                    (now_s() - t0) * 1e3, mn, mx);
        }
        c->a->activate();
        return c->vis->n_embd();
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_split_vision_open: %s\n", e.what());
        return -1;
    }
}

int solo_split_vision_tokens(void* h, int nx, int ny) {
    auto* c = (SplitCtx*)h;
    return c->vis ? c->vis->n_tokens(nx, ny) : -1;
}

int solo_split_vision_encode(void* h, const float* planar, int nx, int ny, float* rows) {
    auto* c = (SplitCtx*)h;
    if (!c->vis) return -1;
    try {
        c->vis->encode(planar, nx, ny, rows);
        c->a->activate();
        return c->vis->n_tokens(nx, ny);
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_split_vision_encode: %s\n", e.what());
        return -1;
    }
}

void solo_split_set_image(void* h, int pos0, int n_tok, const float* rows) {
    auto* c = (SplitCtx*)h;
    c->a->activate();
    c->a->set_image(pos0, n_tok, rows);
}

void solo_split_clear_image(void* h) {
    auto* c = (SplitCtx*)h;
    c->a->activate();
    c->a->clear_image();
}

}  // extern "C"