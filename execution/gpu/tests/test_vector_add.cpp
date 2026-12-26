#include "vector_add.hpp"

#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

namespace {

void expect_vector_add_matches_cpu(size_t n) {
    std::vector<float> a(n);
    std::vector<float> b(n);
    for (size_t i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i % 97) * 0.5f;
        b[i] = static_cast<float>(i % 53) * -0.25f;
    }

    std::vector<float> out;
    aegis::gpu::vector_add_gpu(a, b, out);

    ASSERT_EQ(out.size(), n);
    for (size_t i = 0; i < n; ++i) {
        EXPECT_FLOAT_EQ(out[i], a[i] + b[i]) << "mismatch at index " << i << " for n=" << n;
    }
}

}  // namespace

TEST(VectorAddTest, EmptyInput) {
    expect_vector_add_matches_cpu(0);
}

TEST(VectorAddTest, SingleElement) {
    expect_vector_add_matches_cpu(1);
}

TEST(VectorAddTest, AroundBlockBoundary) {
    expect_vector_add_matches_cpu(255);
    expect_vector_add_matches_cpu(256);
    expect_vector_add_matches_cpu(257);
}

TEST(VectorAddTest, LargePowerOfTwoAndOddSize) {
    expect_vector_add_matches_cpu(1 << 20);  // 1,048,576
    expect_vector_add_matches_cpu(1000003);  // prime > 1M
}

TEST(VectorAddTest, MismatchedSizesThrows) {
    std::vector<float> a(10, 1.0f);
    std::vector<float> b(11, 2.0f);
    std::vector<float> out;
    EXPECT_THROW(aegis::gpu::vector_add_gpu(a, b, out), std::invalid_argument);
}
