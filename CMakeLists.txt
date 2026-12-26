cmake_minimum_required(VERSION 3.20)
project(aegis_execution LANGUAGES CXX CUDA)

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
set_target_properties(aegis-gpu-probe PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

add_executable(aegis-cpu-probe
    execution/cpu/cpu_probe.cpp
)
target_include_directories(aegis-cpu-probe PRIVATE ${SECCOMP_INCLUDE_DIRS} ${CAP_INCLUDE_DIRS})
target_link_libraries(aegis-cpu-probe PRIVATE ${SECCOMP_LIBRARIES} ${CAP_LIBRARIES})
