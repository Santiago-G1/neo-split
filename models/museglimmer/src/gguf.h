// Project Muse: minimal read-only GGUF reader (single file).
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace muse {

struct GGUFValue {
    uint32_t type = 0;
    uint32_t arr_type = 0;
    uint64_t n = 0;
    std::string str;             // scalar string
    std::vector<uint8_t> raw;    // scalar bytes or numeric array bytes

    int64_t as_int() const;
    double as_float() const;
    std::vector<int64_t> as_ints() const;
};

struct Tensor {
    std::string name;
    uint32_t type = 0;
    int nd = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    uint64_t offset = 0;          // relative to the start of tensor data
    size_t nbytes = 0;
    const uint8_t * data = nullptr;

    int64_t nelem() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

class GGUF {
public:
    explicit GGUF(const std::string & path);
    ~GGUF();

    const GGUFValue * kv(const std::string & key) const;
    bool has(const std::string & key) const { return kv(key) != nullptr; }
    int64_t get_int(const std::string & key) const;
    int64_t get_int(const std::string & key, int64_t def) const;
    double get_float(const std::string & key, double def) const;
    const std::string * get_str(const std::string & key) const;
    const Tensor * tensor(const std::string & name) const;
    const Tensor & need(const std::string & name) const;

    std::map<std::string, GGUFValue> kvs;
    std::map<std::string, Tensor> tensors;
    uint64_t data_start = 0;

private:
    int fd_ = -1;
    void * base_ = nullptr;
    size_t size_ = 0;
};

} // namespace muse
