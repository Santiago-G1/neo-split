// Harness: prefill N ids through solo_split_* (two-card split) and generate GEN tokens greedily,
// with lookup drafting off/on, printing the ids and the timing. Correctness check: identical ids.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

extern "C" {
void* solo_split_open(const char* path, int ctx, int batch, int split);
void solo_split_close(void* h);
void solo_split_reset(void* h);
void solo_split_request(void* h, const int* stop, int n_stop, int budget);
int solo_split_prefill(void* h, const int* toks, int n, float temp, int top_k, float top_p, float min_p,
                       unsigned long long seed, int* computed);
int solo_split_step(void* h, int* out, int cap);
void solo_split_draft(void* h, int on);
void solo_split_draft_stats(void* h, long* s);
}
static double now_s() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s MODEL IDS.txt PROMPT_N GEN_N DRAFT(0/1) [OUT.ids]\n", argv[0]); return 2; }
    const char* model = argv[1];
    std::vector<int> ids;
    { std::ifstream f(argv[2]); int x; while (f >> x) ids.push_back(x); }
    int pn = atoi(argv[3]), gen = atoi(argv[4]), draft = atoi(argv[5]);
    if (pn > (int)ids.size()) pn = (int)ids.size();
    ids.resize(pn);
    const char* out = argc > 6 ? argv[6] : nullptr;
    int ctx = pn + gen + 64, batch = 512;
    const char* se = getenv("SPLIT");
    const int split = se ? atoi(se) : 17;
    void* h = solo_split_open(model, ctx, batch, split);
    if (!h) { fprintf(stderr, "open failed\n"); return 1; }
    solo_split_draft(h, draft);
    int stop[1] = {-1};
    solo_split_request(h, stop, 0, gen);
    int comp = 0;
    double t0 = now_s();
    int first = solo_split_prefill(h, ids.data(), pn, 0.f, 0, 1.f, 0.f, 42, &comp);
    double t1 = now_s();
    std::vector<int> got;
    if (first >= 0) got.push_back(first);
    long s0[4] = {0}, s1[4] = {0};
    solo_split_draft_stats(h, s0);
    while ((int)got.size() < gen) {
        int buf[64];
        int n = solo_split_step(h, buf, 64);
        if (n <= 0) break;
        for (int i = 0; i < n && (int)got.size() < gen; ++i) got.push_back(buf[i]);
    }
    double t2 = now_s();
    solo_split_draft_stats(h, s1);
    fprintf(stderr, "prefill %d in %.2f s (%.1f t/s)  decode %zu in %.2f s (%.2f tok/s)  steps %ld drafted %ld accepted %ld\n",
            pn, t1 - t0, pn / (t1 - t0), got.size(), t2 - t1, got.size() / (t2 - t1),
            s1[0] - s0[0], s1[1] - s0[1], s1[2] - s0[2]);
    if (out) { FILE* f = fopen(out, "w"); for (int id : got) fprintf(f, "%d\n", id); fclose(f); }
    solo_split_close(h);
    return 0;
}
