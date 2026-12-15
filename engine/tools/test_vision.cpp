// Encode one preprocessed image with the mmproj in Neo's engine and write the decoder rows.
// usage: test_vision MMPROJ PLANAR.bin NX NY OUT.bin [reps]
#include "vision.h"
#include "util.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s MMPROJ PLANAR.bin NX NY OUT.bin [reps]\n", argv[0]);
        return 2;
    }
    const int nx = atoi(argv[3]), ny = atoi(argv[4]);
    const int reps = argc > 6 ? atoi(argv[6]) : 1;
    FILE* f = fopen(argv[2], "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", argv[2]); return 1; }
    std::vector<float> img((size_t)3 * nx * ny);
    if (fread(img.data(), 4, img.size(), f) != img.size()) { fprintf(stderr, "short image\n"); return 1; }
    fclose(f);
    try {
        solo::Vision v(argv[1], 0);
        const int n_tok = v.n_tokens(nx, ny);
        std::vector<float> rows((size_t)n_tok * v.n_embd());
        v.encode(img.data(), nx, ny, rows.data());  // warm-up
        double best = 1e9, sum = 0;
        for (int r = 0; r < reps; r++) {
            const double t0 = solo::now_s();
            v.encode(img.data(), nx, ny, rows.data());
            const double dt = solo::now_s() - t0;
            if (dt < best) best = dt;
            sum += dt;
        }
        FILE* o = fopen(argv[5], "wb");
        fwrite(rows.data(), 4, rows.size(), o);
        fclose(o);
        double mn = 1e30, mx = -1e30;
        for (float x : rows) { if (x < mn) mn = x; if (x > mx) mx = x; }
        printf("n_tok %d n_embd %d  encode %.3f s (best of %d, mean %.3f)  min %.4f max %.4f\n", n_tok, v.n_embd(),
               best, reps, sum / reps, mn, mx);
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
