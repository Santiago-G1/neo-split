// Validate Neo's in-kernel expert dequant (dq8<T>) against ggml's reference dequantizers.
//   test_deq_gpu ROW.bin N TYPE(20=IQ4_NL, 23=IQ4_XS, 12=Q4_K, 13=Q5_K)
#include "dequant.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
void dequantize_row_iq4_xs(const void* x, float* y, int64_t k);
void dequantize_row_q4_K(const void* x, float* y, int64_t k);
void dequantize_row_q5_K(const void* x, float* y, int64_t k);
}

using namespace solo;

template <int T>
__global__ void k_deq(const uint8_t* __restrict__ row, float* __restrict__ out, int nsb) {
    const int sb = blockIdx.x, j = threadIdx.x;
    float v[8];
    dq8<T>(row, sb, j, v);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[sb * 256 + j * 8 + i] = v[i];
}

template <int T>
static int run(const char* path, int n, const char* name, void (*ref)(const void*, float*, int64_t)) {
    const int rb = n / 256 * sb_bytes<T>();
    std::vector<uint8_t> row(rb);
    FILE* f = fopen(path, "rb");
    if (!f) { perror("open"); return 2; }
    if ((int)fread(row.data(), 1, rb, f) != rb) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);
    uint8_t* d;
    float* o;
    cudaMalloc(&d, rb);
    cudaMalloc(&o, n * 4);
    cudaMemcpy(d, row.data(), rb, cudaMemcpyHostToDevice);
    k_deq<T><<<n / 256, 32>>>(d, o, n / 256);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { fprintf(stderr, "cuda: %s\n", cudaGetErrorString(e)); return 1; }
    std::vector<float> out(n), r(n);
    cudaMemcpy(out.data(), o, n * 4, cudaMemcpyDeviceToHost);
    ref(row.data(), r.data(), n);
    double mx = 0, mr = 0;
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        const double d0 = fabs(out[i] - r[i]);
        const double rr = fabs(r[i]) > 1e-8 ? d0 / fabs(r[i]) : d0;
        if (d0 > mx) mx = d0;
        if (rr > mr) mr = rr;
        if (rr > 0.001 && d0 > 1e-4) ++bad;
    }
    printf("%-8s n=%d maxabs=%.6g maxrel=%.5f%% bad=%d  first: %.6f vs %.6f\n", name, n, mx, mr * 100, bad,
           out[0], r[0]);
    cudaFree(d);
    cudaFree(o);
    return bad ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: test_deq_gpu ROW.bin N TYPE\n"); return 2; }
    const int n = atoi(argv[2]), t = atoi(argv[3]);
    switch (t) {
        case 23: return run<T_IQ4_XS>(argv[1], n, "IQ4_XS", dequantize_row_iq4_xs);
        case 12: return run<T_Q4_K>(argv[1], n, "Q4_K", dequantize_row_q4_K);
        case 13: return run<T_Q5_K>(argv[1], n, "Q5_K", dequantize_row_q5_K);
        default: fprintf(stderr, "type\n"); return 2;
    }
}
