#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void vec_add_kernel(half* __restrict__ out, const half* __restrict__ a,
                                const half* __restrict__ b, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    out[idx] = __hadd(a[idx], b[idx]);
}

__global__ void kv_copy_kernel(half* __restrict__ out, const half* __restrict__ x,
                                int B, int H, int T, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * T * D;
    if (idx >= total) return;
    out[idx] = x[idx];
}

extern "C" int ak_vec_add_f16(void* out, const void* a, const void* b,
                               int N, void* stream) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaStream_t s = stream ? (cudaStream_t)stream : 0;

    vec_add_kernel<<<blocks, threads, 0, s>>>((half*)out, (const half*)a, (const half*)b, N);
    return 0;
}

extern "C" int ak_kv_copy_f16(void* out, const void* x,
                               int B, int H, int T, int D, void* stream) {
    int N = B * H * T * D;
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaStream_t s = stream ? (cudaStream_t)stream : 0;

    kv_copy_kernel<<<blocks, threads, 0, s>>>((half*)out, (const half*)x, B, H, T, D);
    return 0;
}
