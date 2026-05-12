#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void rope_kernel(
    half* __restrict__ out,
    const half* __restrict__ x,
    const float* __restrict__ cos,
    const float* __restrict__ sin,
    int B, int T, int D
) {
    int half_d = D / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * half_d;
    if (idx >= total) return;

    int b = idx / (T * half_d);
    int r = idx % (T * half_d);
    int t = r / half_d;
    int d = r % half_d;

    int offset = (b * T + t) * D;
    half x0 = x[offset + d];
    half x1 = x[offset + d + half_d];
    float c = cos[t * half_d + d];
    float s = sin[t * half_d + d];

    out[offset + d]          = __float2half(__half2float(x0) * c - __half2float(x1) * s);
    out[offset + d + half_d] = __float2half(__half2float(x0) * s + __half2float(x1) * c);
}

extern "C" int ak_rope_f16(void* out, const void* x, const void* cos, const void* sin,
                            int B, int T, int D, void* stream) {
    int half_d = D / 2;
    int total = B * T * half_d;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    cudaStream_t s = stream ? (cudaStream_t)stream : 0;

    rope_kernel<<<blocks, threads, 0, s>>>(
        (half*)out, (const half*)x, (const float*)cos, (const float*)sin, B, T, D);
    return 0;
}
