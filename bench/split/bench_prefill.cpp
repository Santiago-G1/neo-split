// Prefill bench across chunk sizes through solo_split_*: opens the model once, resets between sizes.
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <vector>
extern "C" {
void* solo_split_open(const char* path, int ctx, int batch, int split);
void solo_split_close(void* h);
void solo_split_reset(void* h);
void solo_split_request(void* h, const int* stop, int n_stop, int budget);
int solo_split_prefill(void* h, const int* toks, int n, float temp, int top_k, float top_p, float min_p,
                       unsigned long long seed, int* computed);
}
static double now_s() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL IDS.txt\n", argv[0]); return 2; }
    std::vector<int> ids;
    { std::ifstream f(argv[2]); int x; while (f >> x) ids.push_back(x); }
    const int sizes[] = {26, 64, 128, 256, 512, 1024, 2048};
    const int maxT = 2048;
    const char* se = getenv("SPLIT");
    const int split = se ? atoi(se) : 17;
    void* h = solo_split_open(argv[1], maxT + 256, 2048, split);
    if (!h) { fprintf(stderr, "open failed\n"); return 1; }
    const int* stop = nullptr;
    for (int T : sizes) {
        double tr0 = now_s();
        solo_split_reset(h);
        double tr1 = now_s();
        solo_split_request(h, stop, 0, 1);
        int comp = 0;
        double t0 = now_s();
        solo_split_prefill(h, ids.data(), T, 0.f, 0, 1.f, 0.f, 42, &comp);
        double t1 = now_s();
        printf("T=%4d  prefill %7.1f ms  %6.0f tok/s  reset %5.1f ms  computed %d\n", T, (t1 - t0) * 1e3,
               T / (t1 - t0), (tr1 - tr0) * 1e3, comp);
        fflush(stdout);
    }
    solo_split_close(h);
    return 0;
}
