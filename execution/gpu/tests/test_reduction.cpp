#include "reduction.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <iostream>
#include <vector>

namespace {

double sum_cpu_double(const std::vector<float>& input) {
    double acc = 0.0;
    for (float v : input) {
        acc += static_cast<double>(v);
    }
    return acc;
}

void verify_size(size_t n, float rel_tol = 1e-4f) {
    std::vector<float> input(n);
    for (size_t i = 0; i < n; ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.25f;
    }

    const double expected = sum_cpu_double(input);
    const float actual = aegis::gpu::reduce_sum_gpu(input);
    const float tol = std::max(1e-4f, static_cast<float>(std::fabs(expected)) * rel_tol);
    EXPECT_NEAR(actual, static_cast<float>(expected), tol) << "n=" << n;
}

}  // namespace

TEST(ReductionTest, EmptyInputReturnsZero) {
    EXPECT_FLOAT_EQ(aegis::gpu::reduce_sum_gpu({}), 0.0f);
}

TEST(ReductionTest, SingleElement) {
    EXPECT_FLOAT_EQ(aegis::gpu::reduce_sum_gpu({42.5f}), 42.5f);
}

TEST(ReductionTest, WarpBoundaries) {
    verify_size(31);
    verify_size(32);
    verify_size(33);
}

TEST(ReductionTest, BlockBoundaries) {
    verify_size(255);
    verify_size(256);
    verify_size(257);
}

TEST(ReductionTest, LargeInputsAndTiming) {
    verify_size(1000003);

    constexpr size_t kN = 1 << 20;  // 1,048,576 floats
    std::vector<float> input(kN, 1.0f);
    float kernel_ms = 0.0f;

    // Warm up context
    (void)aegis::gpu::reduce_sum_gpu(input);

    const float sum = aegis::gpu::reduce_sum_gpu(input, &kernel_ms);
    EXPECT_FLOAT_EQ(sum, static_cast<float>(kN));
    std::cout << "[BENCH reduction 1M floats] kernel: " << kernel_ms << " ms\n";
}
