#include "reduction.hpp"
#include "cuda_utils.hpp"

#include <algorithm>
#include <cuda_runtime.h>

namespace aegis::gpu {
namespace {

constexpr unsigned int kWarpSize = 32;
constexpr unsigned int kBlockSize = 256;
constexpr unsigned int kWarpsPerBlock = kBlockSize / kWarpSize;
constexpr unsigned int kMaxBlocks = 1024;

// Reduces a value across the 32 lanes of a single warp using register shuffles
// (no shared memory or __syncthreads needed inside a warp).
__device__ __forceinline__ float warp_reduce_sum(float val) {
    constexpr unsigned int kFullMask = 0xffffffffu;
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

// Each block reduces its assigned elements into one partial sum in out[blockIdx.x].
__global__ void reduce_sum_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    size_t n) {
    __shared__ float warp_sums[kWarpsPerBlock];

    // Grid-stride accumulation so each thread can process multiple elements.
    float sum = 0.0f;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += stride) {
        sum += in[i];
    }

    // Stage 1: reduce within each warp using registers.
    sum = warp_reduce_sum(sum);

    const unsigned int lane = threadIdx.x % kWarpSize;
    const unsigned int warp_id = threadIdx.x / kWarpSize;

    // Lane 0 of each warp writes its partial sum to shared memory.
    if (lane == 0) {
        warp_sums[warp_id] = sum;
    }
    __syncthreads();

    // Stage 2: warp 0 reduces the per-warp sums and writes the block result.
    if (warp_id == 0) {
        float block_sum = (lane < kWarpsPerBlock) ? warp_sums[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            out[blockIdx.x] = block_sum;
        }
    }
}

}  // namespace

float reduce_sum_gpu(const std::vector<float>& input, float* kernel_ms) {
    const size_t n = input.size();
    if (n == 0) {
        if (kernel_ms != nullptr) {
            *kernel_ms = 0.0f;
        }
        return 0.0f;
    }

    const size_t bytes_in = n * sizeof(float);
    unsigned int num_blocks = static_cast<unsigned int>((n + kBlockSize - 1) / kBlockSize);
    num_blocks = std::min(num_blocks, kMaxBlocks);
    const size_t bytes_partials = num_blocks * sizeof(float);

    float* d_in = nullptr;
    float* d_partials = nullptr;
    float* d_final = nullptr;

    try {
        AEGIS_CUDA_CHECK(cudaMalloc(&d_in, bytes_in));
        AEGIS_CUDA_CHECK(cudaMalloc(&d_partials, bytes_partials));
        AEGIS_CUDA_CHECK(cudaMalloc(&d_final, sizeof(float)));

        AEGIS_CUDA_CHECK(cudaMemcpy(d_in, input.data(), bytes_in, cudaMemcpyHostToDevice));

        CudaEventTimer timer;
        if (kernel_ms != nullptr) {
            timer.start();
        }

        // Pass 1: reduce input into num_blocks partial sums.
        reduce_sum_kernel<<<num_blocks, kBlockSize>>>(d_in, d_partials, n);
        AEGIS_CUDA_CHECK(cudaGetLastError());

        // Pass 2: if more than one block ran, reduce the partial sums in a single block.
        const float* result_ptr = d_partials;
        if (num_blocks > 1) {
            reduce_sum_kernel<<<1, kBlockSize>>>(d_partials, d_final, num_blocks);
            AEGIS_CUDA_CHECK(cudaGetLastError());
            result_ptr = d_final;
        }

        if (kernel_ms != nullptr) {
            timer.stop();
            *kernel_ms = timer.elapsed_ms();
        }

        float result = 0.0f;
        AEGIS_CUDA_CHECK(cudaMemcpy(&result, result_ptr, sizeof(float), cudaMemcpyDeviceToHost));

        AEGIS_CUDA_CHECK(cudaFree(d_in));
        AEGIS_CUDA_CHECK(cudaFree(d_partials));
        AEGIS_CUDA_CHECK(cudaFree(d_final));
        return result;
    } catch (...) {
        cudaFree(d_in);
        cudaFree(d_partials);
        cudaFree(d_final);
        throw;
    }
}

}  // namespace aegis::gpu
