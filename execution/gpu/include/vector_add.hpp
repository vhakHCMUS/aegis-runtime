#pragma once

#include <vector>

namespace aegis::gpu {

// Computes out[i] = a[i] + b[i] on the active CUDA device.
// Throws std::invalid_argument if a.size() != b.size().
void vector_add_gpu(
    const std::vector<float>& a,
    const std::vector<float>& b,
    std::vector<float>& out);

}  // namespace aegis::gpu
