#include "vector_add.hpp"
#include "cuda_utils.hpp"

#include <cuda_runtime.h>
#include <stdexcept>

namespace aegis::gpu {
namespace {

constexpr size_t kBlockSize = 256;

__global__ void vector_add_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    size_t n) {
    // Global 1D thread index across all blocks in the grid.
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    // Guard against extra threads launched in the final partial block.
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

}  // namespace

void vector_add_gpu(
    const std::vector<float>& a,
    const std::vector<float>& b,
    std::vector<float>& out) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("vector_add_gpu: input vectors must have the same size");
    }

    const size_t n = a.size();
    out.resize(n);
    if (n == 0) {
        return;
    }

    const size_t bytes = n * sizeof(float);
    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_out = nullptr;

    try {
        AEGIS_CUDA_CHECK(cudaMalloc(&d_a, bytes));
        AEGIS_CUDA_CHECK(cudaMalloc(&d_b, bytes));
        AEGIS_CUDA_CHECK(cudaMalloc(&d_out, bytes));

        AEGIS_CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
        AEGIS_CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

        // Ceiling division so every element gets a thread even when n % kBlockSize != 0.
        const unsigned int grid_size = static_cast<unsigned int>((n + kBlockSize - 1) / kBlockSize);
        vector_add_kernel<<<grid_size, static_cast<unsigned int>(kBlockSize)>>>(d_a, d_b, d_out, n);
        AEGIS_CUDA_CHECK(cudaGetLastError());

        AEGIS_CUDA_CHECK(cudaMemcpy(out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
    } catch (...) {
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_out);
        throw;
    }

    AEGIS_CUDA_CHECK(cudaFree(d_a));
    AEGIS_CUDA_CHECK(cudaFree(d_b));
    AEGIS_CUDA_CHECK(cudaFree(d_out));
}

}  // namespace aegis::gpu
