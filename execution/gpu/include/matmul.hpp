#pragma once

#include <cstddef>
#include <vector>

namespace aegis::gpu {

// Computes C (m x n) = A (m x k) * B (k x n) in row-major layout using a naive
// global-memory CUDA kernel. If kernel_ms != nullptr, writes device kernel time.
void matmul_naive_gpu(
    const std::vector<float>& a,
    const std::vector<float>& b,
    std::vector<float>& c,
    size_t m,
    size_t k,
    size_t n,
    float* kernel_ms = nullptr);

// Same contract as matmul_naive_gpu, using 16x16 shared-memory tiling to reuse
// loaded elements and cut global VRAM traffic.
void matmul_tiled_gpu(
    const std::vector<float>& a,
    const std::vector<float>& b,
    std::vector<float>& c,
    size_t m,
    size_t k,
    size_t n,
    float* kernel_ms = nullptr);

}  // namespace aegis::gpu
