#pragma once
#include <cuda.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace solo {

// Dynamic unified KV/index-key pool on one CUDA device.
// Each sequence gets a full-size contiguous virtual layout, but physical 2 MiB pages are mapped on demand
// from one shared pool whose total size is one full context. No kernels change: they see ordinary pointers.
struct VmmPool {
    int nslots = 0, n_attn = 0, ctx = 0, n_kv = 0, idx_dim = 0;
    size_t gran = 0, rb = 0, kv_bytes = 0, pk_bytes = 0, kv_range = 0, pk_range = 0;
    size_t nvmax = 0;
    CUmemAllocationProp prop{};
    std::vector<CUmemGenericAllocationHandle> handles;
    std::vector<int> free_pages;
    CUdeviceptr kv_va[2] = {0, 0}, pk_va[2] = {0, 0};
    std::vector<uint8_t> kv_mapped[2], pk_mapped[2];
    std::vector<int> kv_page_handle[2], pk_page_handle[2];
    std::vector<int> kv_next_page[2], pk_next_page[2];
    // Optional GPU staging for the slow (GPU1) snapshot state, one per sequence slot, carved from free pool pages.
    struct Stage {
        CUdeviceptr va = 0;
        size_t range = 0, pages = 0;
        std::vector<int> handle;
    } stage[32];

    static size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }
    static size_t plan_bytes(int slots, int n_attn, int ctx, size_t row_bytes, int n_kv, int idx_dim);
    void init(int slots, int n_attn, int ctx, size_t row_bytes, int n_kv, int idx_dim);
    ~VmmPool();
    void* kv_base(int slot) const { return (void*)kv_va[slot]; }
    void* v_base(int slot) const { return (void*)(kv_va[slot] + kv_bytes); }
    float* pk_base(int slot) const { return (float*)pk_va[slot]; }
    void ensure(int slot, size_t length);
    void trim(int slot, size_t length);  // unmap pages beyond a sequence's live/snapshot coverage, keep pool reusable
    void* stage_map(int idx, size_t bytes);      // map a staging buffer from free pool pages (nullptr if not enough free)
    void stage_release(int idx);                 // unmap staging pages and return them to the free pool
    void release_slot(int slot);
    void reset_next_pages(int slot);
};

}  // namespace solo
