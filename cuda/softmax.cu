#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void softmax_kernel(
    half* __restrict__ out,
    const half* __restrict__ x,
    const float* __restrict__ mask,
    int B, int H, int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H;
    if (idx >= total) return;

    int b = idx / H;
    int h = idx % H;
    int offset = (b * H + h) * T;

    float max_val = -1e30f;
    for (int i = 0; i < T; i++) {
        float val = __half2float(x[offset + i]);
        if (mask) val += mask[offset + i];
        if (val > max_val) max_val = val;
    }

    float sum = 0.0f;
    for (int i = 0; i < T; i++) {
        float val = __half2float(x[offset + i]);
        if (mask) val += mask[offset + i];
        float e = expf(val - max_val);
        out[offset + i] = __float2half(e);
        sum += e;
    }

    float inv_sum = 1.0f / (sum + 1e-30f);
    for (int i = 0; i < T; i++) {
        float e = __half2float(out[offset + i]);
        out[offset + i] = __float2half(e * inv_sum);
    }
}

extern "C" int ak_softmax_f16(void* out, const void* x, const void* mask,
                               int B, int H, int T, int D, void* stream) {
    int total = B * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    cudaStream_t s = stream ? (cudaStream_t)stream : 0;

    softmax_kernel<<<blocks, threads, 0, s>>>(
        (half*)out, (const half*)x, (const float*)mask, B, H, T);
    return 0;
}
