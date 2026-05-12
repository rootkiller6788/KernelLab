cmake_minimum_required(VERSION 3.20)
project(apeinx-kernels VERSION 0.1.0 LANGUAGES C CXX CUDA)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")

option(BUILD_TESTS "Build tests" ON)
option(BUILD_BENCHMARKS "Build benchmarks" ON)

enable_testing()

add_library(akernel STATIC
    src/tensor.c
    src/cpu_rmsnorm.c
    src/cpu_rope.c
    src/cpu_softmax.c
    src/cpu_silu.c
    cuda/cuda_runtime.cu
    cuda/rmsnorm.cu
    cuda/rope.cu
    cuda/softmax.cu
    cuda/silu.cu
    cuda/kv_copy.cu
)

target_include_directories(akernel PUBLIC include)
target_compile_options(akernel PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

if(BUILD_TESTS)
    add_executable(test_cuda_vs_cpu tests/test_cuda_vs_cpu.c)
    target_link_libraries(test_cuda_vs_cpu PRIVATE akernel)
    add_test(NAME test_cuda_vs_cpu COMMAND test_cuda_vs_cpu)
endif()

if(BUILD_BENCHMARKS)
    add_executable(bench_rmsnorm bench/bench_rmsnorm.c)
    target_link_libraries(bench_rmsnorm PRIVATE akernel)
    add_executable(bench_all bench/bench_all.c)
    target_link_libraries(bench_all PRIVATE akernel)
endif()
