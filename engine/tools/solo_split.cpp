// Project Neo: two-card layer split runner. Stage A (card 0) embeds and runs trunk layers [0, split); stage B (card 1)
// runs [split, n_layer) and the head. The residual travels through pinned host memory, one handoff per chunk.
//   solo_split MODEL.gguf --tokens IDS.txt [--ctx N] [--batch T] [--split L] [--gen N] [--f16kv]
#include "../src/model.h"
#include "../src/util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <mutex>
#include <thread>
#include <vector>

using namespace solo;

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: solo_split MODEL.gguf --tokens IDS.txt [--ctx N] [--batch T] [--split L] [--gen N] [--f16kv]\n");
        return 2;
    }
    std::string model = argv[1], tokens_path, out = "split", depths_s, ppl_path;
    bool pipe = false, top5 = false;
    std::string dump_path, ppl_dump, ppl_groups_s;
    int ppl_dump_step = 16;
    int ctx = 8192, batch = 512, split = 20, gen = 0, decode = 32, ppl_chunk = 4096, ppl_group = 32, ppl_max = 0, ppl_stride = 0, ppl_w0 = 0;
    bool kv8 = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&]() { return std::string(argv[++i]); };
        if (a == "--tokens") tokens_path = val();
        else if (a == "--ctx") ctx = atoi(val().c_str());
        else if (a == "--batch") batch = atoi(val().c_str());
        else if (a == "--split") split = atoi(val().c_str());
        else if (a == "--gen") gen = atoi(val().c_str());
        else if (a == "--depths") depths_s = val();
        else if (a == "--decode") decode = atoi(val().c_str());
        else if (a == "--ppl") ppl_path = val();
        else if (a == "--ppl-chunk") ppl_chunk = atoi(val().c_str());
        else if (a == "--ppl-group") ppl_group = atoi(val().c_str());
        else if (a == "--ppl-max") ppl_max = atoi(val().c_str());
        else if (a == "--ppl-stride") ppl_stride = atoi(val().c_str());
        else if (a == "--ppl-w0") ppl_w0 = atoi(val().c_str());
        else if (a == "--ppl-groups") ppl_groups_s = val();
        else if (a == "--pipe") pipe = true;
        else if (a == "--top5") top5 = true;
        else if (a == "--dump") dump_path = val();
        else if (a == "--ppl-dump") ppl_dump = val();
        else if (a == "--ppl-dump-step") ppl_dump_step = atoi(val().c_str());
        else if (a == "--out") out = val();
        else if (a == "--f16kv") kv8 = false;
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    std::vector<int> toks;
    if (!tokens_path.empty()) {
        std::ifstream f(tokens_path);
        int v;
        while (f >> v) toks.push_back(v);
    }
    if (toks.empty() && ppl_path.empty()) { fprintf(stderr, "no tokens\n"); return 2; }
    std::vector<int> ppl_groups;
    if (!ppl_groups_s.empty()) {
        size_t p0 = 0;
        while (p0 < ppl_groups_s.size()) {
            size_t p1 = ppl_groups_s.find(',', p0);
            if (p1 == std::string::npos) p1 = ppl_groups_s.size();
            ppl_groups.push_back(atoi(ppl_groups_s.substr(p0, p1 - p0).c_str()));
            p0 = p1 + 1;
        }
    }
    if (ppl_groups.empty()) ppl_groups.push_back(ppl_group);
    int ppl_group_max = 1;
    for (int g : ppl_groups) ppl_group_max = std::max(ppl_group_max, g);

    ModelOptions oa;
    oa.device = 0;
    oa.max_ctx = ctx;
    oa.max_batch = batch;
    oa.kv_int8 = kv8;
    oa.layer_begin = 0;
    oa.layer_end = split;
    oa.load_mtp = false;
    oa.logit_rows = ppl_group_max;
    ModelOptions ob = oa;
    ob.device = 1;
    ob.layer_begin = split;
    ob.layer_end = -1;

    fprintf(stderr, "solo_split: loading stage A (card 0, layers 0..%d)\n", split);
    Model A(model, oa);
    fprintf(stderr, "solo_split: loading stage B (card 1, layers %d..%d)\n", split, A.hp.n_layer);
    Model B(model, ob);

    A.activate();
    A.reset();
    B.activate();
    B.reset();

    if (!ppl_path.empty()) {
        std::vector<int> ids;
        {
            std::ifstream f(ppl_path);
            int v;
            while (f >> v) ids.push_back(v);
        }
        const int C = ppl_chunk, V = A.hp.n_vocab;
        const int stride = ppl_stride > 0 ? ppl_stride : C / 2;
        const int nch = (int)((ids.size() - C + stride - 1) / stride);
        const int nmax = ppl_max > 0 && ppl_max < nch ? ppl_max : nch;
        if (nch < 1) { fprintf(stderr, "ppl: %zu tokens, need %d\n", ids.size(), C); return 2; }
        std::vector<float> lb((size_t)ppl_group_max * V);
        for (int G : ppl_groups) {
        fprintf(stderr, "=== ppl group %d ===\n", G);
        double nll = 0;
        long long cnt = 0;
        for (int c = ppl_w0; c < nmax; ++c) {
            const int base = c * stride;  // sliding window, as llama-perplexity: stride C/2
            A.activate();
            A.reset();
            B.activate();
            B.reset();
            char path[4096];
            FILE* f_nll = nullptr;
            FILE* f_kl = nullptr;
            int npos = 0;
            if (!ppl_dump.empty() && ppl_groups.size() == 1) {
                for (int j = 0; j <= C - 2; ++j)
                    if (j % ppl_dump_step == 0) ++npos;
                snprintf(path, sizeof(path), "%s/neo.nll.w%03d.txt", ppl_dump.c_str(), c);
                f_nll = fopen(path, "w");
                snprintf(path, sizeof(path), "%s/neo.kl.w%03d.bin", ppl_dump.c_str(), c);
                f_kl = fopen(path, "wb");
                if (!f_nll || !f_kl) { fprintf(stderr, "cannot write %s\n", path); return 1; }
                const int32_t hdr[4] = {(int32_t)0x31305152, C, stride, npos};  // 'RQ01'
                fwrite(hdr, 4, 4, f_kl);
            }
            double nll_win = 0;
            long long cnt_win = 0;
            for (int g = 0; g < C; g += G) {
                const int m = std::min(G, C - g);
                A.activate();
                A.forward(ids.data() + base + g, m, g, nullptr, false);
                B.activate();
                B.forward_res(A.stage_res(), m, g, lb.data(), true);
                for (int i = 0; i < m; ++i) {
                    const int p = g + i;
                    if (p > C - 2) continue;
                    const float* row = lb.data() + (size_t)i * V;
                    float mx = row[0];
                    for (int k = 1; k < V; ++k) mx = std::max(mx, row[k]);
                    double sum = 0;
                    for (int k = 0; k < V; ++k) sum += std::exp((double)row[k] - mx);
                    const int tgt = ids[base + p + 1];
                    const double v = -((double)row[tgt] - mx - std::log(sum));
                    if (f_nll) fprintf(f_nll, "%d %.6f\n", p, v);
                    if (f_kl && p % ppl_dump_step == 0) {
                        const float hp[2] = {(float)p, (float)tgt};
                        fwrite(hp, 4, 2, f_kl);
                        fwrite(row, 4, V, f_kl);
                    }
                    if (p < C - stride - 1) continue;  // the scored half, exactly as llama-perplexity
                    nll += v;
                    ++cnt;
                    nll_win += v;
                    ++cnt_win;
                }
            }
            if (f_nll) fclose(f_nll);
            if (f_kl) fclose(f_kl);
            fprintf(stderr, "ppl group %d chunk %d/%d: %.4f (win %.4f)\n", G, c + 1, nch, std::exp(nll / cnt),
                    std::exp(nll_win / cnt_win));
        }
        printf("ppl %.4f over %lld tokens in %d chunks of %d (group %d)\n", std::exp(nll / cnt), cnt, nch, C, G);
        }
        return 0;
    }

    const int n = (int)toks.size();
    const int V = A.hp.n_vocab;
    const int HC = A.hp.hc * A.hp.n_embd;
    float* pbuf[2] = {nullptr, nullptr};
    if (pipe) {
        CK(cudaMallocHost(&pbuf[0], (size_t)batch * HC * 4));
        CK(cudaMallocHost(&pbuf[1], (size_t)batch * HC * 4));
    }
    std::vector<float> logits((size_t)V);
    double t0 = now_s();
    for (int c = 0; c < n; c += batch) {
        const int m = std::min(batch, n - c);
        A.activate();
        A.forward(toks.data() + c, m, c, nullptr, false);
        B.activate();
        B.forward_res(A.stage_res(), m, c, nullptr, false);
    }
    const double t1 = now_s();
    fprintf(stderr, "prefill: %d tokens in %.3f s (%.1f tok/s)\n", n, t1 - t0, n / (t1 - t0));
    if (!dump_path.empty()) {
        std::vector<float> lg((size_t)V);
        B.activate();
        B.last_logits(lg.data());
        FILE* fd = fopen(dump_path.c_str(), "wb");
        fwrite(lg.data(), sizeof(float), lg.size(), fd);
        fclose(fd);
        fprintf(stderr, "dumped %d logits to %s\n", V, dump_path.c_str());
    }
    if (top5) {
        std::vector<float> lg((size_t)V);
        B.activate();
        B.last_logits(lg.data());
        for (int k = 0; k < 5; ++k) {
            int bi = 0;
            for (int i = 1; i < V; ++i)
                if (lg[i] > lg[bi]) bi = i;
            fprintf(stderr, "top%d %d %.4f\n", k + 1, bi, lg[bi]);
            lg[bi] = -1e30f;
        }
    }

    int pos = n;
    SampleParams sp;
    sp.temp = 0.0f;  // greedy
    int tok = 0;
    std::vector<int> gen_ids;
    double t2 = now_s();
    for (int i = 0; i < gen; ++i) {
        B.activate();
        B.sample(1, sp, 42, &tok, nullptr);
        gen_ids.push_back(tok);
        A.activate();
        A.forward(&tok, 1, pos, nullptr, false);
        B.activate();
        B.forward_res(A.stage_res(), 1, pos, nullptr, false);
        ++pos;
    }
    const double t3 = now_s();
    if (gen > 0) fprintf(stderr, "decode: %d tokens in %.3f s (%.2f tok/s)\n", gen, t3 - t2, gen / (t3 - t2));

    FILE* f = fopen((out + ".gen").c_str(), "w");
    for (int id : gen_ids) fprintf(f, "%d\n", id);
    fclose(f);

    auto prefill = [&](const int* src, int from, int to) {
        if (!pipe) {
            for (int p = from; p < to;) {
                const int m = std::min(batch, to - p);
                A.activate();
                A.forward(src + p - from, m, p, nullptr, false);
                B.activate();
                B.forward_res(A.stage_res(), m, p, nullptr, false);
                p += m;
            }
            return;
        }
        struct Item { int slot, pos, count; };
        std::mutex mu;
        std::condition_variable cv;
        std::deque<int> freeq = {0, 1};
        std::deque<Item> readyq;
        bool done = false;
        std::thread ta([&] {
            for (int p = from; p < to;) {
                const int m = std::min(batch, to - p);
                int slot;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return !freeq.empty(); });
                    slot = freeq.front();
                    freeq.pop_front();
                }
                A.activate();
                A.forward(src + p - from, m, p, nullptr, false);
                memcpy(pbuf[slot], A.stage_res(), (size_t)m * HC * 4);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    readyq.push_back({slot, p, m});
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
            B.activate();
            B.forward_res(pbuf[it.slot], it.count, it.pos, nullptr, false);
            {
                std::lock_guard<std::mutex> lk(mu);
                freeq.push_back(it.slot);
            }
            cv.notify_all();
        }
        ta.join();
    };

    if (!depths_s.empty()) {
        std::vector<int> depths;
        size_t p0 = 0;
        while (p0 < depths_s.size()) {
            size_t p1 = depths_s.find(',', p0);
            if (p1 == std::string::npos) p1 = depths_s.size();
            depths.push_back(atoi(depths_s.substr(p0, p1 - p0).c_str()));
            p0 = p1 + 1;
        }
        std::vector<int> synth(batch);
        for (int D : depths) {
            const int start = pos;
            if (D > pos) {
                const double s0 = now_s();
                std::vector<int> st(D - pos);
                for (int i = 0; i < (int)st.size(); ++i)
                    st[i] = 1000 + (int)(((long long)(pos + i) * 7919) % 100000);
                prefill(st.data(), pos, D);
                pos = D;
                const double s1 = now_s();
                fprintf(stderr, "prefill to %d: %d tokens in %.3f s (%.1f tok/s)\n", D, D - start, s1 - s0,
                        (D - start) / (s1 - s0));
            }
            int tok2 = 0;
            const double d0 = now_s();
            for (int i = 0; i < decode; ++i) {
                B.activate();
                B.sample(1, sp, 42, &tok2, nullptr);
                A.activate();
                A.forward(&tok2, 1, pos, nullptr, false);
                B.activate();
                B.forward_res(A.stage_res(), 1, pos, nullptr, false);
                ++pos;
            }
            const double d1 = now_s();
            fprintf(stderr, "decode at %d: %d tokens in %.3f s (%.2f tok/s)\n", D, decode, d1 - d0,
                    decode / (d1 - d0));
        }
    }
    return 0;
}
