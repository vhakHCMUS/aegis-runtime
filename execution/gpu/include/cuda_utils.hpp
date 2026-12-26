#pragma once

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace aegis::gpu {

// Throws std::runtime_error with file/line context if a CUDA call fails.
inline void check_cuda(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("CUDA error at ") + file + ":" + std::to_string(line) +
            " for '" + expr + "': " + cudaGetErrorString(err));
    }
}

#define AEGIS_CUDA_CHECK(expr) ::aegis::gpu::check_cuda((expr), #expr, __FILE__, __LINE__)

// RAII wrapper around CUDA events for measuring device-side execution time.
// Unlike std::chrono on the host, CUDA events record timestamps directly on the
// GPU stream timeline without requiring host polling until elapsed_ms() is called.
class CudaEventTimer {
public:
    CudaEventTimer() {
        AEGIS_CUDA_CHECK(cudaEventCreate(&start_));
        AEGIS_CUDA_CHECK(cudaEventCreate(&stop_));
    }

    ~CudaEventTimer() noexcept {
        if (start_ != nullptr) {
            cudaEventDestroy(start_);
        }
        if (stop_ != nullptr) {
            cudaEventDestroy(stop_);
        }
    }

    CudaEventTimer(const CudaEventTimer&) = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;

    CudaEventTimer(CudaEventTimer&& other) noexcept
        : start_(other.start_), stop_(other.stop_) {
        other.start_ = nullptr;
        other.stop_ = nullptr;
    }

    CudaEventTimer& operator=(CudaEventTimer&& other) noexcept {
        if (this != &other) {
            if (start_ != nullptr) cudaEventDestroy(start_);
            if (stop_ != nullptr) cudaEventDestroy(stop_);
            start_ = other.start_;
            stop_ = other.stop_;
            other.start_ = nullptr;
            other.stop_ = nullptr;
        }
        return *this;
    }

    void start(cudaStream_t stream = nullptr) {
        AEGIS_CUDA_CHECK(cudaEventRecord(start_, stream));
    }

    void stop(cudaStream_t stream = nullptr) {
        AEGIS_CUDA_CHECK(cudaEventRecord(stop_, stream));
    }

    // Blocks the calling host thread until the stop event completes on the GPU
    // and returns elapsed device time in milliseconds.
    float elapsed_ms() const {
        AEGIS_CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        AEGIS_CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }

private:
    cudaEvent_t start_{nullptr};
    cudaEvent_t stop_{nullptr};
};

}  // namespace aegis::gpu
