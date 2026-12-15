// Compare hostdeq.h row dequantization against ggml's reference dequantizers.
#include "hostdeq.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" {
void dequantize_row_q5_K(const void* x, float* y, int64_t k);
void dequantize_row_iq4_nl(const void* x, float* y, int64_t k);
}

static float bf2f(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: test_deq ROW.bin N TYPE(13=q5_K,20=iq4_nl)\n");
        return 2;
    }
    const int n = atoi(argv[2]);
    const uint32_t type = (uint32_t)atoi(argv[3]);
    FILE* f = fopen(argv[1], "rb");
    if (!f) { perror("open"); return 2; }
    std::vector<uint8_t> buf((size_t)n / (type == 20 ? 32 : 256) * (type == 20 ? 18 : 176));
    if (fread(buf.data(), 1, buf.size(), f) != buf.size()) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);

    std::vector<uint16_t> out((size_t)n);
    solo::dequant_row_bf16(type, buf.data(), n, out.data());
    std::vector<float> ref((size_t)n);
    if (type == 13) dequantize_row_q5_K(buf.data(), ref.data(), n);
    else if (type == 20) dequantize_row_iq4_nl(buf.data(), ref.data(), n);
    else { fprintf(stderr, "type\n"); return 2; }

    double maxabs = 0, maxrel = 0;
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        const double a = bf2f(out[i]), b = ref[i];
        const double d = fabs(a - b);
        const double r = fabs(b) > 1e-8 ? d / fabs(b) : d;
        if (d > maxabs) maxabs = d;
        if (r > maxrel) maxrel = r;
        if (r > 0.01 && d > 1e-3) ++bad;
    }
    printf("type=%u n=%d maxabs=%.6g maxrel=%.4f%% bad=%d first: %.6f vs %.6f\n", type, n, maxabs, maxrel * 100, bad,
           bf2f(out[0]), ref[0]);
    return bad ? 1 : 0;
}
