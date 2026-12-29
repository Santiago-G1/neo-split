// Project Muse: minimal GGUF reader. Own implementation; layout follows the public GGUF spec.
#include "gguf.h"

#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace muse {

namespace {

constexpr uint32_t kGGUFMagic = 0x46554747u; // "GGUF"
const int kScalarSize[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

struct Reader {
    const uint8_t * p;
    const uint8_t * end;

    template <typename T>
    T get() {
        if (p + sizeof(T) > end) throw std::runtime_error("gguf: truncated header");
        T v;
        memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }

    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (p + n > end) throw std::runtime_error("gguf: truncated string");
        std::string s((const char *) p, (size_t) n);
        p += n;
        return s;
    }

    void skip_str() {
        const uint64_t n = get<uint64_t>();
        if (p + n > end) throw std::runtime_error("gguf: truncated string");
        p += n;
    }
};

void read_value(Reader & r, uint32_t t, GGUFValue & v) {
    v.type = t;
    if (t == 8) {
        v.str = r.str();
    } else if (t == 9) {
        v.arr_type = r.get<uint32_t>();
        v.n = r.get<uint64_t>();
        if (v.arr_type == 8) {
            // Tokenizer vocab/merges are not needed by the prefill core yet; skip without allocating.
            for (uint64_t i = 0; i < v.n; ++i) r.skip_str();
        } else if (v.arr_type < 13 && kScalarSize[v.arr_type] > 0) {
            if (v.n > (uint64_t) (r.end - r.p) / kScalarSize[v.arr_type]) {
                throw std::runtime_error("gguf: truncated array");
            }
            const size_t nb = kScalarSize[v.arr_type] * (size_t) v.n;
            v.raw.assign(r.p, r.p + nb);
            r.p += nb;
        } else {
            throw std::runtime_error("gguf: unsupported array type");
        }
    } else if (t < 13 && kScalarSize[t] > 0) {
        const int nb = kScalarSize[t];
        if (r.p + nb > r.end) throw std::runtime_error("gguf: truncated scalar");
        v.raw.assign(r.p, r.p + nb);
        r.p += nb;
    } else {
        throw std::runtime_error("gguf: unsupported value type");
    }
}

int64_t scalar_int(uint32_t t, const uint8_t * p) {
    switch (t) {
        case 0: return (int64_t) *p;
        case 1: { int8_t v; memcpy(&v, p, 1); return v; }
        case 2: { uint16_t v; memcpy(&v, p, 2); return v; }
        case 3: { int16_t v; memcpy(&v, p, 2); return v; }
        case 4: { uint32_t v; memcpy(&v, p, 4); return v; }
        case 5: { int32_t v; memcpy(&v, p, 4); return v; }
        case 7: return (int64_t) *p;
        case 10: { uint64_t v; memcpy(&v, p, 8); return (int64_t) v; }
        case 11: { int64_t v; memcpy(&v, p, 8); return v; }
        default: throw std::runtime_error("gguf: value is not an integer");
    }
}

double scalar_float(uint32_t t, const uint8_t * p) {
    switch (t) {
        case 6: { float v; memcpy(&v, p, 4); return (double) v; }
        case 12: { double v; memcpy(&v, p, 8); return v; }
        case 8: case 9: throw std::runtime_error("gguf: value is not a scalar number");
        default: return (double) scalar_int(t, p);
    }
}

void qtype_info(uint32_t t, int & block, int & bytes) {
    switch (t) {
        case 0: block = 1; bytes = 4; return;      // F32
        case 1: block = 1; bytes = 2; return;      // F16
        case 30: block = 1; bytes = 2; return;     // BF16
        case 12: block = 256; bytes = 144; return; // Q4_K
        default: throw std::runtime_error("gguf: unsupported tensor type " + std::to_string(t));
    }
}

} // namespace

int64_t GGUFValue::as_int() const {
    if (type == 8 || type == 9) throw std::runtime_error("gguf: value is not a scalar");
    return scalar_int(type, raw.data());
}

double GGUFValue::as_float() const {
    if (type == 8 || type == 9) throw std::runtime_error("gguf: value is not a scalar");
    return scalar_float(type, raw.data());
}

std::vector<int64_t> GGUFValue::as_ints() const {
    if (type != 9) return {as_int()};
    if (arr_type == 8) throw std::runtime_error("gguf: string array is not numeric");
    std::vector<int64_t> out((size_t) n);
    const int es = kScalarSize[arr_type];
    for (uint64_t i = 0; i < n; ++i) out[(size_t) i] = scalar_int(arr_type, raw.data() + i * es);
    return out;
}

GGUF::GGUF(const std::string & path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("gguf: cannot open " + path);
    struct stat st;
    if (::fstat(fd_, &st) != 0 || st.st_size <= 0) throw std::runtime_error("gguf: cannot stat " + path);
    size_ = (size_t) st.st_size;
    base_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (base_ == MAP_FAILED) {
        base_ = nullptr;
        throw std::runtime_error("gguf: mmap failed for " + path);
    }

#ifdef MADV_SEQUENTIAL
    ::madvise(base_, size_, MADV_SEQUENTIAL);
#endif
    Reader r{(const uint8_t *) base_, (const uint8_t *) base_ + size_};
    const uint32_t magic = r.get<uint32_t>();
    if (magic != kGGUFMagic) throw std::runtime_error("gguf: bad magic");
    const uint32_t version = r.get<uint32_t>();
    if (version < 2 || version > 3) throw std::runtime_error("gguf: unsupported version");
    const uint64_t n_tensors = r.get<uint64_t>();
    const uint64_t n_kv = r.get<uint64_t>();

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = r.str();
        const uint32_t type = r.get<uint32_t>();
        GGUFValue value;
        read_value(r, type, value);
        if (key == "general.alignment") alignment = (uint64_t) value.as_int();
        kvs.emplace(key, std::move(value));
    }
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::runtime_error("gguf: alignment must be a power of two");
    }

    for (uint64_t i = 0; i < n_tensors; ++i) {
        Tensor t;
        t.name = r.str();
        t.nd = (int) r.get<uint32_t>();
        if (t.nd < 1 || t.nd > 4) throw std::runtime_error("gguf: bad tensor rank for " + t.name);
        for (int d = 0; d < t.nd; ++d) t.ne[d] = (int64_t) r.get<uint64_t>();
        t.type = r.get<uint32_t>();
        t.offset = r.get<uint64_t>();

        int block = 0, bytes = 0;
        qtype_info(t.type, block, bytes);
        const int64_t nelem = t.nelem();
        if (nelem <= 0 || nelem % block != 0) {
            throw std::runtime_error("gguf: tensor shape/type mismatch for " + t.name);
        }
        t.nbytes = (size_t) (nelem / block) * bytes;
        tensors.emplace(t.name, std::move(t));
    }

    const size_t hdr = (size_t) (r.p - (const uint8_t *) base_);
    data_start = (hdr + alignment - 1) / alignment * alignment;
    if (data_start > size_) throw std::runtime_error("gguf: data start past end of file");
    for (auto & entry : tensors) {
        Tensor & t = entry.second;
        if (t.offset > size_ - data_start || t.nbytes > size_ - data_start - t.offset) {
            throw std::runtime_error("gguf: tensor data out of file bounds: " + t.name);
        }
        t.data = (const uint8_t *) base_ + data_start + t.offset;
    }
}

GGUF::~GGUF() {
    if (base_ != nullptr) ::munmap(base_, size_);
    if (fd_ >= 0) ::close(fd_);
}

const GGUFValue * GGUF::kv(const std::string & key) const {
    auto it = kvs.find(key);
    return it == kvs.end() ? nullptr : &it->second;
}

int64_t GGUF::get_int(const std::string & key) const {
    const GGUFValue * v = kv(key);
    if (!v) throw std::runtime_error("gguf: missing key " + key);
    return v->as_int();
}

int64_t GGUF::get_int(const std::string & key, int64_t def) const {
    const GGUFValue * v = kv(key);
    return v ? v->as_int() : def;
}

double GGUF::get_float(const std::string & key, double def) const {
    const GGUFValue * v = kv(key);
    return v ? v->as_float() : def;
}

const std::string * GGUF::get_str(const std::string & key) const {
    const GGUFValue * v = kv(key);
    return (v && v->type == 8) ? &v->str : nullptr;
}

const Tensor * GGUF::tensor(const std::string & name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}

const Tensor & GGUF::need(const std::string & name) const {
    const Tensor * t = tensor(name);
    if (!t) throw std::runtime_error("gguf: missing tensor " + name);
    return *t;
}

} // namespace muse
