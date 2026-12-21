#include "vmm.h"
#include <algorithm>
#include <stdexcept>
#include <string>

namespace solo {

static void ck_cu(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    throw std::runtime_error(std::string("VMM ") + what + ": " + (s ? s : "unknown"));
}


static size_t slot_pages_at(int n_attn, int ctx, size_t rb, int idx_dim, size_t gran, size_t length) {
    if (!length) return 0;
    const size_t seg = (size_t)ctx * rb;
    const size_t used = length * rb;
    const size_t kv_bytes = (size_t)n_attn * seg;
    auto union_pages = [&](auto start_at, size_t count, size_t bytes) {
        size_t total = 0;
        bool have = false;
        size_t cs = 0, ce = 0;
        for (size_t i = 0; i < count; ++i) {
            const size_t off = start_at(i);
            const size_t s = off / gran;
            const size_t e = (off + bytes + gran - 1) / gran;
            if (!have) { cs = s; ce = e; have = true; }
            else if (s <= ce) { if (e > ce) ce = e; }
            else { total += ce - cs; cs = s; ce = e; }
        }
        if (have) total += ce - cs;
        return total;
    };
    size_t kvp = union_pages([&](size_t i) { return i < (size_t)n_attn ? i * seg : kv_bytes + (i - n_attn) * seg; },
                             (size_t)2 * n_attn, used);
    const size_t nvmax = (size_t)ctx / 4 + 1;
    const size_t layer = nvmax * (size_t)idx_dim * 4;
    size_t blocks = std::min(nvmax, (length + 3) / 4 + 1);
    const size_t pk_used = blocks * (size_t)idx_dim * 4;
    size_t pkp = union_pages([&](size_t i) { return i * layer; }, (size_t)n_attn, pk_used);
    return kvp + pkp;
}

static size_t worst_extra_pages(int slots, int n_attn, int ctx, size_t rb, int idx_dim, size_t gran) {
    if (slots <= 1) return 0;
    std::vector<size_t> g((size_t)ctx + 1);
    for (int l = 0; l <= ctx; ++l) g[(size_t)l] = slot_pages_at(n_attn, ctx, rb, idx_dim, gran, (size_t)l);
    size_t best = 0;
    for (int l1 = 0; l1 <= ctx; ++l1) {
        const size_t s = g[(size_t)l1] + g[(size_t)(ctx - l1)];
        if (s > best) best = s;
    }
    return best > g[(size_t)ctx] ? best - g[(size_t)ctx] : 0;
}

size_t VmmPool::plan_bytes(int slots, int n_attn, int ctx, size_t row_bytes, int n_kv, int idx_dim) {
    const size_t gran = 2ULL << 20;
    const size_t rb = (size_t)n_kv * row_bytes;
    const size_t kv = (size_t)n_attn * (size_t)ctx * rb;
    const size_t pk = (size_t)n_attn * ((size_t)ctx / 4 + 1) * (size_t)idx_dim * 4;
    const size_t pages = round_up(2 * kv, gran) / gran + round_up(pk, gran) / gran +
                         worst_extra_pages(slots, n_attn, ctx, rb, idx_dim, gran);
    return pages * gran;
}

void VmmPool::reset_next_pages(int slot) {
    const size_t seg_bytes = (size_t)ctx * rb;
    for (int ai = 0; ai < n_attn; ++ai) {
        kv_next_page[slot][ai] = (int)(((size_t)ai * seg_bytes) / gran);
        kv_next_page[slot][n_attn + ai] = (int)((kv_bytes + (size_t)ai * seg_bytes) / gran);
    }
    const size_t layer_bytes = nvmax * (size_t)idx_dim * 4;
    for (int ai = 0; ai < n_attn; ++ai)
        pk_next_page[slot][ai] = (int)(((size_t)ai * layer_bytes) / gran);
}

void VmmPool::init(int slots, int n_attn_, int ctx_, size_t row_bytes, int n_kv_, int idx_dim_) {
    nslots = slots; n_attn = n_attn_; ctx = ctx_; n_kv = n_kv_; idx_dim = idx_dim_;
    rb = (size_t)n_kv * row_bytes;
    kv_bytes = (size_t)n_attn * (size_t)ctx * rb;
    pk_bytes = (size_t)n_attn * ((size_t)ctx / 4 + 1) * (size_t)idx_dim * 4;
    nvmax = (size_t)ctx / 4 + 1;
    if (slots < 1 || slots > 2) throw std::runtime_error("VMM: 1 or 2 slots");
    ck_cu(cuInit(0), "cuInit");
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    CUdevice cudev = 0;
    ck_cu(cuCtxGetDevice(&cudev), "cuCtxGetDevice");
    prop.location.id = (int)cudev;
    ck_cu(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
          "cuMemGetAllocationGranularity");
    if (gran == 0) throw std::runtime_error("VMM: zero granularity");
    kv_range = round_up(2 * kv_bytes, gran);
    pk_range = round_up(pk_bytes, gran);
    const size_t kv_pages = kv_range / gran, pk_pages = pk_range / gran;
    const size_t extra = worst_extra_pages(slots, n_attn, ctx, rb, idx_dim, gran);
    const size_t npages = kv_pages + pk_pages + extra;
    handles.resize(npages);
    for (size_t i = 0; i < npages; ++i) ck_cu(cuMemCreate(&handles[i], gran, &prop, 0), "cuMemCreate");
    free_pages.reserve(npages);
    for (size_t i = 0; i < npages; ++i) free_pages.push_back((int)i);
    CUmemAccessDesc ad{};
    ad.location = prop.location;
    ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    for (int s = 0; s < slots; ++s) {
        ck_cu(cuMemAddressReserve(&kv_va[s], kv_range, gran, 0, 0), "reserve KV");
        ck_cu(cuMemAddressReserve(&pk_va[s], pk_range, gran, 0, 0), "reserve PK");
        kv_mapped[s].assign(kv_pages, 0);
        pk_mapped[s].assign(pk_pages, 0);
        kv_page_handle[s].assign(kv_pages, -1);
        pk_page_handle[s].assign(pk_pages, -1);
        kv_next_page[s].resize((size_t)2 * n_attn);
        pk_next_page[s].resize((size_t)n_attn);
        reset_next_pages(s);
        // Touch nothing: pages are mapped lazily by ensure().
    }
    (void)ad;
}

VmmPool::~VmmPool() {
    try {
        for (int i = 0; i < 32; ++i) stage_release(i);
        for (int s = 0; s < nslots; ++s) release_slot(s);
        for (int s = 0; s < nslots; ++s) {
            if (kv_va[s]) cuMemAddressFree(kv_va[s], kv_range);
            if (pk_va[s]) cuMemAddressFree(pk_va[s], pk_range);
            kv_va[s] = pk_va[s] = 0;
        }
        for (auto& h : handles) if (h) cuMemRelease(h);
        handles.clear();
    } catch (...) {
    }
}

void VmmPool::ensure(int slot, size_t length) {
    if (slot < 0 || slot >= nslots) throw std::runtime_error("VMM: bad slot");
    length = std::min(length, (size_t)ctx);
    if (!length) return;
    CUmemAccessDesc ad{};
    ad.location = prop.location;
    ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    auto map_one = [&](CUdeviceptr va, std::vector<uint8_t>& mapped, std::vector<int>& ph, size_t page) {
        if (page >= mapped.size()) throw std::runtime_error("VMM: page out of range");
        if (mapped[page]) return;
        if (free_pages.empty())
            throw std::runtime_error("unified KV pool exhausted (two sequences exceed the shared context)");
        int hi = free_pages.back();
        free_pages.pop_back();
        ck_cu(cuMemMap(va + page * gran, gran, 0, handles[(size_t)hi], 0), "cuMemMap");
        ck_cu(cuMemSetAccess(va + page * gran, gran, &ad, 1), "cuMemSetAccess");
        mapped[page] = 1;
        ph[page] = hi;
    };
    const size_t seg_bytes = (size_t)ctx * rb;
    const size_t used = length * rb;
    for (int ai = 0; ai < n_attn; ++ai) {
        const size_t koff = (size_t)ai * seg_bytes;
        const size_t voff = kv_bytes + koff;
        const long kend = (long)((koff + used + gran - 1) / gran);
        for (long p = kv_next_page[slot][ai]; p < kend; ++p)
            map_one(kv_va[slot], kv_mapped[slot], kv_page_handle[slot], (size_t)p);
        if (kend > kv_next_page[slot][ai]) kv_next_page[slot][ai] = (int)kend;
        const long vend = (long)((voff + used + gran - 1) / gran);
        for (long p = kv_next_page[slot][n_attn + ai]; p < vend; ++p)
            map_one(kv_va[slot], kv_mapped[slot], kv_page_handle[slot], (size_t)p);
        if (vend > kv_next_page[slot][n_attn + ai]) kv_next_page[slot][n_attn + ai] = (int)vend;
    }
    const size_t blocks = std::min(nvmax, (length + 3) / 4 + 1);
    const size_t layer_bytes = nvmax * (size_t)idx_dim * 4;
    const size_t pk_used = blocks * (size_t)idx_dim * 4;
    for (int ai = 0; ai < n_attn; ++ai) {
        const size_t off = (size_t)ai * layer_bytes;
        const long end = (long)((off + pk_used + gran - 1) / gran);
        for (long p = pk_next_page[slot][ai]; p < end; ++p)
            map_one(pk_va[slot], pk_mapped[slot], pk_page_handle[slot], (size_t)p);
        if (end > pk_next_page[slot][ai]) pk_next_page[slot][ai] = (int)end;
    }
}

void VmmPool::trim(int slot, size_t length) {
    if (slot < 0 || slot >= nslots) return;
    length = std::min(length, (size_t)ctx);
    std::vector<uint8_t> want_kv(kv_mapped[slot].size(), 0), want_pk(pk_mapped[slot].size(), 0);
    auto mark = [&](std::vector<uint8_t>& want, size_t off, size_t used) {
        if (!used) return;
        const size_t sp = off / gran, ep = (off + used + gran - 1) / gran;
        for (size_t p = sp; p < ep && p < want.size(); ++p) want[p] = 1;
    };
    const size_t seg_bytes = (size_t)ctx * rb, used = length * rb;
    for (int ai = 0; ai < n_attn; ++ai) {
        const size_t koff = (size_t)ai * seg_bytes;
        mark(want_kv, koff, used);
        mark(want_kv, kv_bytes + koff, used);
    }
    const size_t blocks = std::min(nvmax, (length + 3) / 4 + 1);
    const size_t layer_bytes = nvmax * (size_t)idx_dim * 4;
    const size_t pk_used = length ? blocks * (size_t)idx_dim * 4 : 0;
    for (int ai = 0; ai < n_attn; ++ai) mark(want_pk, (size_t)ai * layer_bytes, pk_used);
    for (size_t p = 0; p < kv_mapped[slot].size(); ++p) {
        if (!kv_mapped[slot][p] || want_kv[p]) continue;
        cuMemUnmap(kv_va[slot] + p * gran, gran);
        free_pages.push_back(kv_page_handle[slot][p]);
        kv_mapped[slot][p] = 0;
        kv_page_handle[slot][p] = -1;
    }
    for (size_t p = 0; p < pk_mapped[slot].size(); ++p) {
        if (!pk_mapped[slot][p] || want_pk[p]) continue;
        cuMemUnmap(pk_va[slot] + p * gran, gran);
        free_pages.push_back(pk_page_handle[slot][p]);
        pk_mapped[slot][p] = 0;
        pk_page_handle[slot][p] = -1;
    }
    for (int ai = 0; ai < n_attn; ++ai) {
        const size_t koff = (size_t)ai * seg_bytes;
        kv_next_page[slot][ai] = (int)(used ? (koff + used + gran - 1) / gran : koff / gran);
        kv_next_page[slot][n_attn + ai] = (int)(used ? (kv_bytes + koff + used + gran - 1) / gran : (kv_bytes + koff) / gran);
        pk_next_page[slot][ai] = (int)(pk_used ? ((size_t)ai * layer_bytes + pk_used + gran - 1) / gran
                                               : ((size_t)ai * layer_bytes) / gran);
    }
}

void* VmmPool::stage_map(int idx, size_t bytes) {
    if (idx < 0 || idx > 31) return nullptr;
    Stage& st = stage[idx];
    if (st.va) return (void*)st.va;
    const size_t range = round_up(bytes, gran);
    const size_t pages = range / gran;
    if (pages == 0 || free_pages.size() < pages) return nullptr;
    ck_cu(cuMemAddressReserve(&st.va, range, gran, 0, 0), "reserve stage");
    st.range = range;
    st.pages = pages;
    st.handle.assign(pages, -1);
    CUmemAccessDesc ad{};
    ad.location = prop.location;
    ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    try {
        for (size_t i = 0; i < pages; ++i) {
            const int hi = free_pages.back();
            free_pages.pop_back();
            ck_cu(cuMemMap(st.va + i * gran, gran, 0, handles[(size_t)hi], 0), "map stage");
            ck_cu(cuMemSetAccess(st.va + i * gran, gran, &ad, 1), "access stage");
            st.handle[i] = hi;
        }
    } catch (...) {
        stage_release(idx);
        throw;
    }
    return (void*)st.va;
}

void VmmPool::stage_release(int idx) {
    if (idx < 0 || idx > 31) return;
    Stage& st = stage[idx];
    if (!st.va) return;
    for (size_t i = 0; i < st.pages; ++i) {
        if (st.handle[i] < 0) continue;
        cuMemUnmap(st.va + i * gran, gran);
        free_pages.push_back(st.handle[i]);
    }
    if (st.va) cuMemAddressFree(st.va, st.range);
    st.va = 0;
    st.range = st.pages = 0;
    st.handle.clear();
}

void VmmPool::release_slot(int slot) {
    if (slot < 0 || slot >= nslots) return;
    for (size_t p = 0; p < kv_mapped[slot].size(); ++p) {
        if (!kv_mapped[slot][p]) continue;
        cuMemUnmap(kv_va[slot] + p * gran, gran);
        free_pages.push_back(kv_page_handle[slot][p]);
        kv_mapped[slot][p] = 0;
        kv_page_handle[slot][p] = -1;
    }
    for (size_t p = 0; p < pk_mapped[slot].size(); ++p) {
        if (!pk_mapped[slot][p]) continue;
        cuMemUnmap(pk_va[slot] + p * gran, gran);
        free_pages.push_back(pk_page_handle[slot][p]);
        pk_mapped[slot][p] = 0;
        pk_page_handle[slot][p] = -1;
    }
    reset_next_pages(slot);
}

}  // namespace solo
