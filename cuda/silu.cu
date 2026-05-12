#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void silu_kernel(half* __restrict__ out, const half* __restrict__ x, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = __half2float(x[idx]);
    float sig = 1.0f / (1.0f + expf(-val));
    out[idx] = __float2half(val * sig);
}

extern "C" int ak_silu_f16(void* out, const void* x, int N, void* stream) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaStream_t s = stream ? (cudaStream_t)stream : 0;

    silu_kernel<<<blocks, threads, 0, s>>>((half*)out, (const half*)x, N);
    return 0;
}
