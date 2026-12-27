#include "matmul.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

std::vector<float> matmul_cpu(
    const std::vector<float>& a,
    const std::vector<float>& b,
    size_t m,
    size_t k,
    size_t n) {
    std::vector<float> c(m * n, 0.0f);
    for (size_t row = 0; row < m; ++row) {
        for (size_t col = 0; col < n; ++col) {
            float sum = 0.0f;
            for (size_t i = 0; i < k; ++i) {
                sum += a[row * k + i] * b[i * n + col];
            }
            c[row * n + col] = sum;
        }
    }
    return c;
}

void fill_matrix(std::vector<float>& mat, float scale, int mod) {
    for (size_t i = 0; i < mat.size(); ++i) {
        mat[i] = static_cast<float>(static_cast<int>(i % mod) - mod / 2) * scale;
    }
}

void verify_shape(size_t m, size_t k, size_t n) {
    std::vector<float> a(m * k);
    std::vector<float> b(k * n);
    fill_matrix(a, 0.1f, 17);
    fill_matrix(b, 0.1f, 13);

    const std::vector<float> expected = matmul_cpu(a, b, m, k, n);

    std::vector<float> c_naive;
    std::vector<float> c_tiled;
    aegis::gpu::matmul_naive_gpu(a, b, c_naive, m, k, n);
    aegis::gpu::matmul_tiled_gpu(a, b, c_tiled, m, k, n);

    ASSERT_EQ(c_naive.size(), expected.size());
    ASSERT_EQ(c_tiled.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(c_naive[i], expected[i], 1e-4f) << "naive mismatch at " << i;
        EXPECT_NEAR(c_tiled[i], expected[i], 1e-4f) << "tiled mismatch at " << i;
    }
}

}  // namespace

TEST(MatmulTest, SingleElement) {
    verify_shape(1, 1, 1);
}

TEST(MatmulTest, NonMultipleOfTileSize) {
    verify_shape(15, 17, 19);
    verify_shape(33, 65, 17);
}

TEST(MatmulTest, ExactTileMultiple) {
    verify_shape(16, 16, 16);
    verify_shape(64, 64, 64);
}

TEST(MatmulTest, LargerMatrixMatchesAndReportsTiming) {
    constexpr size_t kN = 512;
    std::vector<float> a(kN * kN);
    std::vector<float> b(kN * kN);
    fill_matrix(a, 0.05f, 19);
    fill_matrix(b, 0.05f, 11);

    std::vector<float> c_naive;
    std::vector<float> c_tiled;
    float naive_ms = 0.0f;
    float tiled_ms = 0.0f;

    // Warm up context
    aegis::gpu::matmul_naive_gpu(a, b, c_naive, kN, kN, kN);

    aegis::gpu::matmul_naive_gpu(a, b, c_naive, kN, kN, kN, &naive_ms);
    aegis::gpu::matmul_tiled_gpu(a, b, c_tiled, kN, kN, kN, &tiled_ms);

    ASSERT_EQ(c_naive.size(), c_tiled.size());
    for (size_t i = 0; i < c_naive.size(); ++i) {
        EXPECT_NEAR(c_tiled[i], c_naive[i], 1e-3f);
    }

    std::cout << "[BENCH 512x512] naive: " << naive_ms
              << " ms | tiled: " << tiled_ms
              << " ms | speedup: " << (tiled_ms > 0.0f ? naive_ms / tiled_ms : 0.0f) << "x\n";
}

TEST(MatmulTest, InvalidDimensionsThrows) {
    std::vector<float> a(6, 1.0f);
    std::vector<float> b(6, 1.0f);
    std::vector<float> c;
    EXPECT_THROW(aegis::gpu::matmul_naive_gpu(a, b, c, 2, 4, 2), std::invalid_argument);
    EXPECT_THROW(aegis::gpu::matmul_tiled_gpu(a, b, c, 2, 3, 5), std::invalid_argument);
}
