cmake_minimum_required(VERSION 3.20)
project(aegis_execution LANGUAGES CXX CUDA)

# Avoid propagating an older CUDA host compiler libgcc/libstdc++ path ahead of the CXX linker.
list(FILTER CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES EXCLUDE REGEX "/lib/gcc/")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

find_package(PkgConfig REQUIRED)
pkg_check_modules(SECCOMP REQUIRED libseccomp)
pkg_check_modules(CAP REQUIRED libcap)

add_executable(aegis-gpu-probe
    execution/gpu/src/gpu_probe.cu
)
target_include_directories(aegis-gpu-probe PRIVATE execution/gpu/include)
set_target_properties(aegis-gpu-probe PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

add_library(aegis-gpu-kernels STATIC
    execution/gpu/kernels/vector_add.cu
    execution/gpu/kernels/matmul.cu
    execution/gpu/kernels/reduction.cu
)
target_include_directories(aegis-gpu-kernels PUBLIC execution/gpu/include)

add_executable(aegis-cpu-probe
    execution/cpu/cpu_probe.cpp
)
target_include_directories(aegis-cpu-probe PRIVATE ${SECCOMP_INCLUDE_DIRS} ${CAP_INCLUDE_DIRS})
target_link_libraries(aegis-cpu-probe PRIVATE ${SECCOMP_LIBRARIES} ${CAP_LIBRARIES})

option(AEGIS_BUILD_TESTS "Build C++/CUDA unit tests" ON)
if(AEGIS_BUILD_TESTS)
    enable_testing()
    find_package(GTest REQUIRED)
    find_package(CUDAToolkit REQUIRED)

    add_executable(aegis-test-cuda-utils
        execution/gpu/tests/test_cuda_utils.cpp
    )
    target_include_directories(aegis-test-cuda-utils PRIVATE execution/gpu/include)
    target_link_libraries(aegis-test-cuda-utils PRIVATE GTest::gtest_main CUDA::cudart)
    add_test(NAME cuda_utils COMMAND aegis-test-cuda-utils)

    add_executable(aegis-test-vector-add
        execution/gpu/tests/test_vector_add.cpp
    )
    target_link_libraries(aegis-test-vector-add PRIVATE aegis-gpu-kernels GTest::gtest_main CUDA::cudart)
    add_test(NAME vector_add COMMAND aegis-test-vector-add)

    add_executable(aegis-test-matmul
        execution/gpu/tests/test_matmul.cpp
    )
    target_link_libraries(aegis-test-matmul PRIVATE aegis-gpu-kernels GTest::gtest_main CUDA::cudart)
    add_test(NAME matmul COMMAND aegis-test-matmul)

    add_executable(aegis-test-reduction
        execution/gpu/tests/test_reduction.cpp
    )
    target_link_libraries(aegis-test-reduction PRIVATE aegis-gpu-kernels GTest::gtest_main CUDA::cudart)
    add_test(NAME reduction COMMAND aegis-test-reduction)
endif()
