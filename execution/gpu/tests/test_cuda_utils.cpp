#include "cuda_utils.hpp"

#include <gtest/gtest.h>
#include <stdexcept>
#include <utility>

TEST(CudaUtilsTest, CheckSuccessDoesNotThrow) {
    EXPECT_NO_THROW(AEGIS_CUDA_CHECK(cudaSuccess));
}

TEST(CudaUtilsTest, CheckErrorThrowsWithContext) {
    EXPECT_THROW(
        AEGIS_CUDA_CHECK(cudaErrorInvalidValue),
        std::runtime_error);
}

TEST(CudaUtilsTest, EventTimerMeasuresMemset) {
    void* dev_ptr = nullptr;
    constexpr size_t kBytes = 16 * 1024 * 1024;  // 16 MiB
    AEGIS_CUDA_CHECK(cudaMalloc(&dev_ptr, kBytes));

    aegis::gpu::CudaEventTimer timer;
    timer.start();
    AEGIS_CUDA_CHECK(cudaMemset(dev_ptr, 0, kBytes));
    timer.stop();

    const float ms = timer.elapsed_ms();
    EXPECT_GE(ms, 0.0f);

    AEGIS_CUDA_CHECK(cudaFree(dev_ptr));
}

TEST(CudaUtilsTest, EventTimerSupportsMove) {
    aegis::gpu::CudaEventTimer original;
    aegis::gpu::CudaEventTimer moved(std::move(original));
    moved.start();
    moved.stop();
    EXPECT_GE(moved.elapsed_ms(), 0.0f);
}
