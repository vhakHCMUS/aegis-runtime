#pragma once

#include <vector>

namespace aegis::gpu {

// Computes the sum of all elements in input on the active CUDA device using
// shared memory and warp-shuffle (__shfl_down_sync) reduction.
// If kernel_ms != nullptr, writes the total device kernel execution time.
float reduce_sum_gpu(const std::vector<float>& input, float* kernel_ms = nullptr);

}  // namespace aegis::gpu
