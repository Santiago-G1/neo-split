// Project Neo: C API for the two-card layer split (solo_split_server). One context, one sequence, two Models.
// No MTP, no drafting, no parking: those stay in the single-card Generator.
#include "model.h"
#include "sample.h"
#include "vision.h"
#include "util.h"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <memory>
#include <vector>

using namespace solo;

struct SplitCtx {
    std::unique_ptr<Model> a, b;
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
        c->a.reset(new Model(path, oa));
        c->b.reset(new Model(path, ob));
        c->a->activate();
        c->b->activate();
        c->hc = c->b->hp.hc * c->b->hp.n_embd;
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
        size_t k = 0;
        while (k < (size_t)n && k < c->seq.size() && toks[k] == c->seq[k]) ++k;
        if (k != c->seq.size() || k > (size_t)n) {  // the prompt does not extend what the cards hold: start over
            c->a->activate();
            c->a->reset();
            c->b->activate();
            c->b->reset();
            c->seq.clear();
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
        c->a->activate();
        c->a->forward(&c->last, 1, c->pos, nullptr, false);
        c->b->activate();
        c->b->forward_res(c->a->stage_res(), 1, c->pos, nullptr, false);
        c->seq.push_back(c->last);
        ++c->pos;
        int tok = -1;
        c->b->sample(1, c->sp, c->seed + c->pos, &tok, nullptr);
        // Hand the end-of-generation token back so the server can classify it (finish "stop" or
        // "mark"); swallowing it makes every natural end of turn look like a length cut.
        for (int s : c->stop)
            if (tok == s) { c->stopped = true; out[0] = tok; return 1; }
        if (c->budget > 0) --c->budget;
        c->last = tok;
        out[0] = tok;
        return 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "solo_split_step: %s\n", e.what());
        return -2;
    }
}

int solo_split_force(void* h, int tok) {
    auto* c = (SplitCtx*)h;
    try {
        c->a->activate();
        c->a->forward(&tok, 1, c->pos, nullptr, false);
        c->b->activate();
        c->b->forward_res(c->a->stage_res(), 1, c->pos, nullptr, false);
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

void solo_split_reset(void* h) {
    auto* c = (SplitCtx*)h;
    c->a->activate();
    c->a->reset();
    c->b->activate();
    c->b->reset();
    c->pos = 0;
    c->stopped = false;
    c->last = -1;
    c->seq.clear();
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