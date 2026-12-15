// Project Neo: the qwen3vl_merger vision tower (mmproj) on the GPU.
#pragma once
#include <memory>
#include <string>

namespace solo {

// The vision tower of a qwen3vl_merger projector. encode() takes the preprocessed image (planar RGB,
// normalized with mean = std = 0.5, [3][ny][nx] float32, both sides a multiple of 32) and returns the
// decoder rows [n_tok][2048] float32 on the host, one per 2x2 patch block, in raster order.
class Vision {
public:
    Vision(const std::string& mmproj, int device);
    ~Vision();
    void encode(const float* planar, int nx, int ny, float* rows);
    int n_tokens(int nx, int ny) const;
    int n_embd() const;
    struct Impl;

private:
    std::unique_ptr<Impl> im;
};

}  // namespace solo
