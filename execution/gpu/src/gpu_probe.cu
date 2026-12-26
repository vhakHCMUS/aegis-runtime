#include <cuda_runtime.h>
#include <iostream>

int main() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(err) << '\n';
        return 1;
    }
    std::cout << "Detected GPUs: " << count << '\n';
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, i);
        size_t free_bytes = 0, total_bytes = 0;
        cudaMemGetInfo(&free_bytes, &total_bytes);
        std::cout << "GPU " << i << ": " << prop.name
                  << " | Compute Capability: " << prop.major << "." << prop.minor
                  << " | SMs: " << prop.multiProcessorCount
                  << " | VRAM Free: " << (free_bytes >> 20) << " MiB"
                  << " / Total: " << (total_bytes >> 20) << " MiB\n";
    }
    return 0;
}
