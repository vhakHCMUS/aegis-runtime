#include "matmul.hpp"
#include "cuda_utils.hpp"

#include <cuda_runtime.h>
#include <stdexcept>

namespace aegis::gpu {
namespace {

constexpr int kTileSize = 16;

// Naive kernel: each thread computes one output element C[row, col] by reading
// an entire row of A and column of B directly from global VRAM.
__global__ void matmul_naive_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    size_t m,
    size_t k,
    size_t n) {
    const size_t row = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (row >= m || col >= n) {
        return;
    }

    float sum = 0.0f;
    for (size_t i = 0; i < k; ++i) {
        sum += a[row * k + i] * b[i * n + col];
    }
    c[row * n + col] = sum;
}

// Tiled kernel: each block cooperatively loads 16x16 tiles of A and B into fast
// on-chip shared memory, multiplies the tile, and accumulates across all tiles.
__global__ void matmul_tiled_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    size_t m,
    size_t k,
    size_t n) {
    __shared__ float tile_a[kTileSize][kTileSize];
    __shared__ float tile_b[kTileSize][kTileSize];

    const size_t row = static_cast<size_t>(blockIdx.y) * kTileSize + threadIdx.y;
    const size_t col = static_cast<size_t>(blockIdx.x) * kTileSize + threadIdx.x;

    float sum = 0.0f;
    const size_t num_tiles = (k + kTileSize - 1) / kTileSize;

    for (size_t t = 0; t < num_tiles; ++t) {
        const size_t a_col = t * kTileSize + threadIdx.x;
        const size_t b_row = t * kTileSize + threadIdx.y;

        // Zero-pad out-of-bounds positions so non-multiples of kTileSize stay correct.
        tile_a[threadIdx.y][threadIdx.x] =
            (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] =
            (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;

        // Wait until all threads in the block finish loading the current tiles.
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < kTileSize; ++i) {
            sum += tile_a[threadIdx.y][i] * tile_b[i][threadIdx.x];
        }

        // Wait before the next loop iteration overwrites shared memory tiles.
        __syncthreads();
    }

    if (row < m && col < n) {
        c[row * n + col] = sum;
    }
}

void run_matmul(
    const std::vector<float>& a,
    const std::vector<float>& b,
    std::vector<float>& c,
    size_t m,
    size_t k,
    size_t n,
    bool tiled,
    float* kernel_ms) {
    if (a.size() != m * k || b.size() != k * n) {
        throw std::invalid_argument("matmul: matrix dimensions do not match input vector sizes");
    }

    c.resize(m * n);
    if (m == 0 || k == 0 || n == 0) {
        std::fill(c.begin(), c.end(), 0.0f);
        if (kernel_ms != nullptr) {
            *kernel_ms = 0.0f;
        }
        return;
    }

    const size_t bytes_a = a.size() * sizeof(float);
    const size_t bytes_b = b.size() * sizeof(float);
    const size_t bytes_c = c.size() * sizeof(float);

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;

    try {
        AEGIS_CUDA_CHECK(cudaMalloc(&d_a, bytes_a));
        AEGIS_CUDA_CHECK(cudaMalloc(&d_b, bytes_b));
        AEGIS_CUDA_CHECK(cudaMalloc(&d_c, bytes_c));

        AEGIS_CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes_a, cudaMemcpyHostToDevice));
        AEGIS_CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes_b, cudaMemcpyHostToDevice));

        const dim3 block(kTileSize, kTileSize);
        const dim3 grid(
            static_cast<unsigned int>((n + kTileSize - 1) / kTileSize),
            static_cast<unsigned int>((m + kTileSize - 1) / kTileSize));

        CudaEventTimer timer;
        if (kernel_ms != nullptr) {
            timer.start();
        }
        if (tiled) {
            matmul_tiled_kernel<<<grid, block>>>(d_a, d_b, d_c, m, k, n);
        } else {
            matmul_naive_kernel<<<grid, block>>>(d_a, d_b, d_c, m, k, n);
        }
        AEGIS_CUDA_CHECK(cudaGetLastError());
        if (kernel_ms != nullptr) {
            timer.stop();
            *kernel_ms = timer.elapsed_ms();
        }

        AEGIS_CUDA_CHECK(cudaMemcpy(c.data(), d_c, bytes_c, cudaMemcpyDeviceToHost));
    } catch (...) {
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
        throw;
    }

    AEGIS_CUDA_CHECK(cudaFree(d_a));
    AEGIS_CUDA_CHECK(cudaFree(d_b));
    AEGIS_CUDA_CHECK(cudaFree(d_c));
}

}  // namespace

void matmul_naive_gpu(
    const std::vector<float>& a,
    const std::vector<float>& b,
    std::vector<float>& c,
    size_t m,
    size_t k,
    size_t n,
    float* kernel_ms) {
    run_matmul(a, b, c, m, k, n, /*tiled=*/false, kernel_ms);
}

void matmul_tiled_gpu(
    const std::vector<float>& a,
    const std::vector<float>& b,
    std::vector<float>& c,
    size_t m,
    size_t k,
    size_t n,
    float* kernel_ms) {
    run_matmul(a, b, c, m, k, n, /*tiled=*/true, kernel_ms);
}

}  // namespace aegis::gpu
