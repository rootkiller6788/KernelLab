#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>

static int cuda_initialized = 0;

int ak_cuda_init(void) {
    if (cuda_initialized) return 0;
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA init failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    cuda_initialized = 1;
    return 0;
}

void ak_cuda_cleanup(void) {
    if (cuda_initialized) {
        cudaDeviceReset();
        cuda_initialized = 0;
    }
}

static void check_kernel(cudaError_t err, const char* name) {
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", name, cudaGetErrorString(err));
    }
}

static int div_up(int a, int b) { return (a + b - 1) / b; }
